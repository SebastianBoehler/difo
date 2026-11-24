"""Build-time health screen for the static-pivot sparse LU on one UIFO topology.

The sparse part of the root LU is never re-pivoted (only the dense root block is
partially pivoted), so its accuracy rests on the matrix family.  ``screen`` evaluates, at
random, saturated (near-bound / near-resonance) and optional caller-supplied points:

* backward error: S x = b (random b, every sweep row) solved with the static-pivot
  factors; normwise ||S x - b|| / (||S|| ||x|| + ||b||).  A stable pivoted LU gives
  ~1e-16; static pivoting fails exactly by inflating it.
* growth max|L\\U| / max|S|.  Without core refinement the loss error tracks ~eps x growth;
  with the default 2 core-refinement steps it stays at the refined-reference level up to
  the largest growth seen in validation (6.9e9).
* the min-pivot ratio (reported, not gated: it is scale-dependent).
* the ampl/freq core-sharing guard.

``ok`` <=> backward <= 1e-12 and growth <= 1e8 and everything finite.  Not ok ->
``patch_uifo_problem(kind="auto")`` uses the dense partially pivoted LU.  On 35 screened
topologies one (2140138500, growth 6.9e9) was flagged.  The screen samples a topology; it
cannot follow an optimizer into every new resonance, which is why the default engine also
refines every core solve.
"""

from __future__ import annotations

import numpy as np

GROWTH_MAX = 1e8
BACKWARD_MAX = 1e-12


def _setups(problem):
    return (("q", problem._q_arrays), ("ampl", problem._ampl_arrays), ("freq", problem._freq_arrays))


def pivot_health(problem, carrier_refine=3):
    """jit-able z -> {setup: (min |u_kk| / max|S|, growth max|L\\U| / max|S|)} over all sweep rows."""
    import jax.numpy as jnp

    from . import _engine as E
    from . import _sparselu as SL
    from .utils import sigmoid_bounding

    def f(z):
        x = sigmoid_bounding(z, problem.bounds)
        out = {}
        for name, a in _setups(problem):
            st = E.setup_state(dict(a), x, "root", carrier_refine)
            piv, growth = SL.pivot_stats(st["lu_plan"], E.factor(st), st["s"])
            out[name] = (jnp.min(piv), jnp.max(growth))
        return out

    return f


def backward_probe(problem, carrier_refine=3):
    """jit-able z -> {setup: (max backward error of the root LU, max rel. difference to a dense LU)}."""
    import jax
    import jax.numpy as jnp
    from jax import vmap

    from . import _engine as E
    from . import _schur as SC
    from . import _sparselu as SL
    from .utils import sigmoid_bounding

    def f(z):
        x = sigmoid_bounding(z, problem.bounds)
        out = {}
        for name, a in _setups(problem):
            st = E.setup_state(dict(a), x, "root", carrier_refine)
            n = st["plan"].keep.size
            key = jax.random.PRNGKey(n)
            b = jax.random.normal(key, (n,)) + 1j * jax.random.normal(jax.random.split(key)[0], (n,))
            fac = E.factor(st)
            xs = vmap(lambda fr: SL.solve(st["lu_plan"], fr, b, 0))(fac)
            S = SC.dense_schur(st["plan"], st["s"])
            xd = vmap(lambda m: jnp.linalg.solve(m, b))(S)
            res = jnp.einsum("rij,rj->ri", S, xs) - b
            snorm = jnp.max(jnp.sum(jnp.abs(S), axis=-1), axis=-1)  # inf-norm per row
            bwd = jnp.max(jnp.abs(res), axis=-1) / (snorm * jnp.max(jnp.abs(xs), axis=-1) + jnp.max(jnp.abs(b)))
            fwd = jnp.linalg.norm(xs - xd, axis=-1) / jnp.linalg.norm(xd, axis=-1)
            out[name] = (jnp.max(bwd), jnp.max(fwd))
        return out

    return f


def screen(
    problem,
    n_random=8,
    n_edge=8,
    x_points=None,
    seed=0,
    growth_max=GROWTH_MAX,
    backward_max=BACKWARD_MAX,
    carrier_refine=3,
):
    """Screen ``problem`` (n_random + n_edge sampled points plus bounded ``x_points``); returns a report dict."""
    import jax
    import jax.numpy as jnp

    from .uifo import can_share_core

    rng = np.random.default_rng(seed)
    n = problem.n_params
    zs = [rng.normal(0, 2, n) for _ in range(n_random)]
    for _ in range(n_edge):
        z = rng.normal(0, 2, n)
        m = rng.random(n) < 0.5
        z[m] = rng.choice([-1, 1], m.sum()) * rng.uniform(15, 27, m.sum())
        zs.append(z)
    if x_points is not None:
        lo, hi = np.asarray(problem.bounds[0]), np.asarray(problem.bounds[1])
        for x in np.atleast_2d(np.asarray(x_points, float)):
            s = np.clip((x - lo) / (hi - lo), 1e-300, 1 - 1e-16)
            zs.append(np.log(s) - np.log1p(-s))
    f = jax.jit(pivot_health(problem, carrier_refine))
    pr = jax.jit(backward_probe(problem, carrier_refine))
    piv, growth, per, bwd, fwd = np.inf, 0.0, {}, 0.0, 0.0
    # np.maximum / np.minimum propagate NaN (the builtins drop it: max(0.0, nan) is 0.0).
    hi, lo = (lambda a, b: float(np.maximum(a, b))), (lambda a, b: float(np.minimum(a, b)))
    for z in zs:
        for b_, f_ in jax.device_get(pr(jnp.asarray(z))).values():
            bwd, fwd = hi(bwd, b_), hi(fwd, f_)
        for k, (p, g) in jax.device_get(f(jnp.asarray(z))).items():
            piv, growth = lo(piv, p), hi(growth, g)
            q = per.setdefault(k, [np.inf, 0.0])
            q[0], q[1] = lo(q[0], p), hi(q[1], g)
    share = bool(can_share_core(problem))
    ok = bool(
        np.isfinite(piv) and np.isfinite(growth) and np.isfinite(bwd) and growth <= growth_max and bwd <= backward_max
    )
    return dict(
        ok=ok,
        share_core=share,
        min_rel_pivot=piv,
        max_growth=growth,
        backward=bwd,
        forward_vs_dense=fwd,
        per_setup=per,
        n_points=len(zs),
        growth_max=growth_max,
        backward_max=backward_max,
    )
