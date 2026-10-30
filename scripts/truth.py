"""Double-double "truth" check of the UIFO loss and gradient.

The reference pipeline is rerun with every dense solve done by iterative refinement whose
residual b - A x is computed in double-double (Ogita-Rump-Oishi Dot2 with Dekker
TwoProduct, vectorised numpy) and corrections in float64.  This converges to the solution
of the float64-stored systems whenever cond(A) * eps < ~1, unlike plain float64
refinement, whose residual carries the same rounding as the LU.  The gradient goes
through a custom_vjp adjoint solve done the same way.  Slow (numpy callbacks); use it to
adjudicate points where differometor, the refined reference and the fast engine disagree.

    python scripts/truth.py SEED [POINT ...]      (POINT: rand0, rand1, edge0; default edge0)
    python scripts/truth.py 1428616627 edge0      # the saturated point of the accuracy finding
    python scripts/truth.py SEED design:TASK --designs designs.jsonl --grid gravitune:4_8
"""

import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_SPLIT = 134217729.0  # 2^27 + 1


def _two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def _two_prod(a, b):
    p = a * b
    ah = _SPLIT * a
    ah = ah - (ah - a)
    al = a - ah
    bh = _SPLIT * b
    bh = bh - (bh - b)
    bl = b - bh
    return p, al * bl - (((p - ah * bh) - al * bh) - ah * bl)


def _dot2_residual(A, b, x):
    """b - A @ x for real A (N, M), b (N, K), x (M, K) in double-double, rounded once."""
    s, c = b.copy(), np.zeros_like(b)
    for j in np.nonzero(np.any(A != 0, axis=0))[0]:
        p, e = _two_prod(np.broadcast_to(-A[:, j][:, None], b.shape), np.broadcast_to(x[j][None, :], b.shape))
        s, f = _two_sum(s, p)
        c += f + e
    return s + c


def residual(A, b, x):
    """complex b - A x in double-double (real embedding)."""
    ar, ai, xr, xi = A.real, A.imag, x.real, x.imag
    rr = _dot2_residual(np.concatenate([ar, -ai], 1), b.real, np.concatenate([xr, xi]))
    ri = _dot2_residual(np.concatenate([ai, ar], 1), b.imag, np.concatenate([xr, xi]))
    return rr + 1j * ri


def solve_np(A, B, iters=4):
    A, B = np.asarray(A, np.complex128), np.asarray(B, np.complex128)
    Af = A.reshape(-1, *A.shape[-2:])
    vec = B.ndim == A.ndim - 1
    Bf = B.reshape(-1, B.shape[-1]) if vec else B.reshape(-1, *B.shape[-2:])
    out = np.empty_like(Bf)
    for k in range(Af.shape[0]):
        a, bk = Af[k], Bf[k]
        cols = bk[:, None] if vec else bk
        xs = np.linalg.solve(a, cols)
        for _ in range(iters):
            xs = xs + np.linalg.solve(a, residual(a, cols, xs))
        out[k] = xs[:, 0] if vec else xs
    return out.reshape(B.shape)


def _truth_call(m, r):
    return jax.pure_callback(solve_np, jax.ShapeDtypeStruct(r.shape, jnp.complex128), m, r, vmap_method="broadcast_all")


@jax.custom_vjp
def truth_solve(matrix, rhs):
    """A^{-1} b; reverse mode through A^T bbar = ct solved the same way, Abar = -bbar x^T."""
    return _truth_call(matrix.astype(jnp.complex128), rhs.astype(jnp.complex128))


def _fwd(matrix, rhs):
    x = truth_solve(matrix, rhs)
    return x, (matrix.astype(jnp.complex128), x, jnp.zeros((), rhs.dtype), jnp.zeros((), matrix.dtype))


def _bwd(res, ct):
    m, x, bdt, mdt = res
    bbar = _truth_call(m.T, ct.astype(jnp.complex128))
    abar = -(bbar[:, None] * x[None, :] if x.ndim == 1 else bbar @ x.T)
    return abar.astype(mdt.dtype), bbar.astype(bdt.dtype)


truth_solve.defvjp(_fwd, _bwd)


def truth_eval_core(problem):
    import differometor.simulate  # noqa: F401

    from differometor_fast.reference import differometor_eval_core

    sim = sys.modules["differometor.simulate"]
    base = differometor_eval_core(problem)

    def eval_core(x):
        original = sim.solve
        sim.solve = truth_solve
        try:
            return base(x)
        finally:
            sim.solve = original

    return eval_core


def main():
    import argparse
    import warnings

    import parity

    import differometor_fast as dff
    from differometor_fast import reference as R

    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("points", nargs="*", default=["edge0"])
    ap.add_argument("--grid", default=dff.grids.DEFAULT_GRID)
    ap.add_argument("--designs", default="", help="JSONL of design points (see parity.py) for design:TASK points")
    a = ap.parse_args()
    seed, tags = a.seed, a.points
    warnings.filterwarnings("ignore", message="differometor_fast is verified")
    prob = dff.make_uifo_problem(a.grid, size=3, topology_seed=seed)
    designs = parity.load_designs(a.designs, 0).get(seed, [])
    pts = {t: x for t, x, _ in parity.points_for(seed, prob, 2, 1, designs)}
    fns = {
        "differometor": R.value_and_grad_x(prob, R.differometor_eval_core(prob)),
        "refin": R.value_and_grad_x(prob, R.refined_eval_core(prob)),
        "fast": R.value_and_grad_x(prob, dff.make_eval_core(prob, allow_unverified=True)),
        "dense": R.value_and_grad_x(prob, dff.make_eval_core(prob, "dense", allow_unverified=True)),
    }
    tf = R.value_and_grad_x(prob, truth_eval_core(prob))
    for t in tags:
        x = jnp.asarray(pts[t])
        (lt, at), gt = jax.device_get(tf(x))
        row = dict(seed=seed, point=t, grid=a.grid, loss_truth=float(lt), feasible_truth=bool(at["is_feasible"]))
        for k, f in fns.items():
            (l, a), g = jax.device_get(f(x))
            row[f"{k}_vs_truth.loss_rel"] = float(abs(l - lt) / abs(lt))
            row[f"{k}_vs_truth.grad_rel"] = float(np.linalg.norm(g - gt) / np.linalg.norm(gt))
            row[f"{k}_vs_truth.feasible_equal"] = bool(a["is_feasible"] == at["is_feasible"])
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
