"""The fast simulator: differometor's carrier / signal / quantum-noise model, new schedule.

Per built setup (``run_build_step`` arrays) and optimized-parameter vector:

1. carrier: grouped component evaluation, dense carrier system (one sweep row, N ~ 300),
   LU refined on a double-double residual until every component has settled
   (``_compensated_jax``; ``carrier_refine=0``: differometor's unrefined solve),
   differentiated implicitly through ``lax.custom_linear_solve`` (the cotangent also goes
   through a refined solve);
2. signal: [A | b] as static entries plus dynamic entries (grouped evaluation, carrier
   scaling and sideband conjugation per entry; no dense matrix is rebuilt), exact
   unit-pivot elimination to the Schur system S (``_schur``);
3. one factorisation of S per sweep row -- static-pattern sparse LU with a dense pivoted
   root block (``kind="root"``) or a dense partially pivoted LU (``kind="dense"``, the
   fallback) -- reused for the adjoint detector-weight solve, the signal solve and the
   noise-covariance solve (stacked with the signal right-hand side);
4. the signal and noise solves of the full system A x = b are refined on its compensated
   residual until settled, with the Schur elimination and the factors of S as the solver
   inside the refinement (``core_refine=2``, the default: S itself is formed with rounded
   products, so only A's residual resolves the last bits); they are differentiated
   implicitly with the sparse A, so reverse mode produces cotangents only at the dynamic
   entries. ``core_refine=1`` refines each Schur-core solve once in float64 instead (about
   2x faster, ~1e-12 relative, and ill-conditioned points lose more), ``0`` not at all.

All complex gathers and scatters go through float64 views (``_indexing``).
"""

from __future__ import annotations

import numpy as np

from . import _compensated_jax as CJ
from . import _indexing as C
from . import _schur as SC
from . import _sparselu as SL
from ._entries import eval_entries, make_entry_plan
from ._lazy import jax, jnp, lax, vmap
from ._linalg import loop_refined, lu_solve
from ._lru import LRU
from ._shared import shared
from .build import LINKING_FUNCTIONS
from .components import F0, H_PLANCK, UNIT_VACUUM

KINDS = ("root", "dense")
CARRIER_REFINE = 3  # > 0: compensated refinement of the carrier solve until settled
# 2 (default): refine the full signal system on a compensated residual until settled (incl.
# the implicit-diff transposes); 1: one float64 refinement step on each Schur-core solve
# (faster, ~1e-12 relative); 0: none.
CORE_REFINE = 2
_LU_PLANS = LRU(16)
_CPU_DROPIN_ROOT_MIN = 32


# --------------------------------------------------------------------------- helpers
def _expand(array, indices, values):
    """differometor.simulate.expand_parameters, without a scatter."""
    tiled = jnp.tile(array, (values.shape[1], 1))
    return C.set_at(tiled, C.static(indices), values.T, 1)


def _conj_mask(rows, cols, c):
    """Sideband blocks that differometor conjugates (after carrier scaling)."""
    b1 = (rows >= c) & (rows < 2 * c) & (cols >= c) & (cols < 2 * c)
    b2 = (rows >= 2 * c) & (cols < c)
    b3 = (rows >= c) & (rows < 2 * c) & (cols >= 2 * c)
    return b1 | b2 | b3


def _changing(a):
    return np.concatenate(
        [
            C.static(a["carrier_changing_parameter_indices"]).ravel(),
            C.static(a["signal_changing_parameter_indices"]).ravel(),
        ]
    )


def _flat_set(m, rows, cols, vals):
    """m (R, a, b) with m[:, rows, cols] = vals (last write wins on duplicates, as .at[].set)."""
    r, a, b = m.shape
    flat = np.asarray(rows) * b + np.asarray(cols)
    _, last = np.unique(flat[::-1], return_index=True)
    keep = np.sort(flat.size - 1 - last)
    return C.set_at(m.reshape(r, a * b), flat[keep], C.take(vals, keep, 1), 1).reshape(r, a, b)


def _refined(sol, steps):
    """custom_linear_solve solver: sol(b) followed by ``steps`` float64 refinement steps."""

    def solve(matvec, b):
        x = sol(b)
        for _ in range(steps):
            x = x + sol(b - matvec(x))
        return x

    return solve


# --------------------------------------------------------------------------- stages
def carrier_stage(a, optimized_parameters, refine=CARRIER_REFINE):
    return carrier_solve(a, *carrier_inputs(a, optimized_parameters), refine)


def carrier_inputs(a, optimized_parameters):
    """Parameters (carrier sweep rows), qhd phases, carrier entry plan and static matrix."""
    p0 = a["parameters"]
    parameters = C.set_at(
        p0,
        C.static(a["optimized_parameter_indices"]),
        C.take(optimized_parameters, C.static(a["optimized_value_indices"]))[None],
        1,
    )
    linked = C.take(parameters[0], C.static(a["linked_indices"]))
    outputs = vmap(lambda i, x: lax.switch(i, LINKING_FUNCTIONS, x))(a["linking_function_indices"], linked)
    parameters = C.set_at(parameters, C.static(a["indices_to_link"]), outputs[None], 1)
    qhd = jnp.exp(1j * jnp.radians(C.take(parameters[0], C.static(a["qhd_parameter_indices"]))))
    parameters = _expand(parameters, a["carrier_changing_parameter_indices"], a["carrier_changing_values"])
    cm = C.static(a["carrier_matrix"])
    ep = make_entry_plan(
        a["carrier_function_input_indices"],
        a["carrier_function_indices"],
        a["carrier_output_indices"],
        a["carrier_matrix_indices"],
        cm.shape,
        C.static(a["carrier_changing_parameter_indices"]),
    )
    return parameters, qhd, ep, cm


def carrier_solve(a, parameters, qhd, ep, cm, refine=CARRIER_REFINE, w=None):
    """The carrier solution; ``w``: precomputed entry values (else evaluated here)."""
    w = eval_entries(ep, parameters) if w is None else w
    m = _flat_set(jnp.broadcast_to(jnp.asarray(cm), (w.shape[0], *cm.shape)), ep.rows, ep.cols, w)
    m = m.astype(jnp.complex128)
    if refine <= 0:  # exactly differometor's carrier solve
        return parameters, qhd, vmap(jnp.linalg.solve)(m[:, :, :-1], m[:, :, -1])

    n = cm.shape[0]
    static = np.asarray(cm)[:, :n] != 0
    inside = np.asarray(ep.cols) < n
    static[np.asarray(ep.rows)[inside], np.asarray(ep.cols)[inside]] = True
    pattern = CJ.Pattern(*np.nonzero(static), n)
    transposed = pattern.transposed()

    def solve(A, b):
        # The loss can hinge on dark-port carrier amplitudes ~1e-18 of the largest one,
        # whose componentwise error after plain LU reaches O(1) at near-resonant points;
        # a float64 residual cannot resolve them, a double-double one can.
        fixed = lax.stop_gradient(A)
        if SL.level_mode() == "host":  # NumPy inverse, no LAPACK call in the program
            inv = SL.host_inverse(fixed)
            sol, tsol = (lambda r: inv @ r), (lambda r: inv.T @ r)
        else:
            lu, _, perm = lax.linalg.lu(fixed)
            sol, tsol = (lambda r: lu_solve(lu, perm, r, 0)), (lambda r: lu_solve(lu, perm, r, 1))
        values = fixed[pattern.rows, pattern.cols]
        return lax.custom_linear_solve(
            lambda x: A @ x,
            b,
            solve=CJ.refined(sol, lambda r, hi, lo: pattern.residual(values, r, hi, lo)),
            transpose_solve=CJ.refined(tsol, lambda r, hi, lo: transposed.residual(values, r, hi, lo)),
        )

    return parameters, qhd, vmap(solve)(m[:, :, :-1], m[:, :, -1])


def signal_stage(a, parameters, carrier):
    """Expanded parameters, the Schur plan and the dynamic entry values w (R, M)."""
    return signal_finish(a, *signal_inputs(a, parameters), carrier)


def signal_inputs(a, parameters):
    parameters = _expand(parameters, a["signal_changing_parameter_indices"], a["signal_changing_values"])
    sm = C.static(a["signal_matrix"])
    ep = make_entry_plan(
        a["signal_function_input_indices"],
        a["signal_function_indices"],
        a["signal_output_indices"],
        a["signal_matrix_indices"],
        sm.shape,
        _changing(a),
    )
    return parameters, ep, sm


def signal_positions(a, ep, sm, n_carrier):
    """Positions of the dynamic signal entries (updated entries, then carrier-placed static
    ones), the w slot of each carrier placement, the extra positions and the Schur plan
    (numpy only; ``n_carrier``: length of the carrier solution)."""
    n, ncol = sm.shape
    place = C.static(a["signal_carrier_placing_indices"])
    p_rows, p_cols = place[0] % n, place[1] % ncol
    key = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(ep.rows, ep.cols))}
    if len(key) != len(ep.rows):
        raise NotImplementedError("duplicate updated signal-matrix positions")
    extra = []
    for r, c in zip(p_rows, p_cols):
        if (int(r), int(c)) not in key:
            key[(int(r), int(c))] = len(ep.rows) + len(extra)
            extra.append((int(r), int(c)))
    extra = np.array(extra, dtype=np.int64).reshape(-1, 2)
    d_rows = np.concatenate([ep.rows, extra[:, 0]])
    d_cols = np.concatenate([ep.cols, extra[:, 1]])
    slot = np.array([key[(int(r), int(c))] for r, c in zip(p_rows, p_cols)], dtype=np.int64)
    rr, cc = np.meshgrid(np.arange(n), np.arange(ncol), indexing="ij")
    static = np.where(_conj_mask(rr, cc, n_carrier), np.conj(sm), sm)
    return d_rows, d_cols, slot, extra, SC.make_plan(static, d_rows, d_cols)


def signal_finish(a, parameters, ep, sm, carrier, v=None):
    c = carrier.shape[1]
    d_rows, d_cols, slot, extra, plan = signal_positions(a, ep, sm, c)
    cidx = C.static(a["signal_carrier_indices"]).ravel()
    v = eval_entries(ep, parameters) if v is None else v
    rows = parameters.shape[0]
    w = jnp.concatenate([v, jnp.broadcast_to(jnp.asarray(sm[extra[:, 0], extra[:, 1]]), (rows, len(extra)))], 1)
    w = C.set_at(w, slot, -C.take(w, slot, 1) * C.take(carrier, cidx, 1), 1)
    conj = np.nonzero(_conj_mask(d_rows, d_cols, c))[0]
    w = C.set_at(w, conj, jnp.conj(C.take(w, conj, 1)), 1)
    return parameters, plan, w


def selections(a, qhd, carrier, rows):
    """Detector selection vectors with carrier weighting, (D, R, N), as differometor."""
    nsv = a["noise_selection_vectors"]
    pl = C.static(a["qhd_placing_indices"]).reshape(-1, 3)
    flat = np.ravel_multi_index(pl.T, nsv.shape)
    factor = C.set_at(jnp.ones(nsv.size, jnp.result_type(nsv, qhd)), flat, qhd).reshape(nsv.shape)
    nsv = jnp.tile(nsv * factor, (1, carrier.shape[0], 1))
    cs = carrier.shape[1]
    upper = nsv[:, :, :cs] * carrier
    lower = jnp.conjugate(nsv[:, :, cs : 2 * cs] * carrier)
    sel = jnp.concatenate([upper, lower, nsv[:, :, 2 * cs :]], axis=2)
    return jnp.broadcast_to(sel, (sel.shape[0], rows, sel.shape[2]))


def lu_plan(plan, root_min=0):
    key = (plan.keep.size, plan.s_rows.tobytes(), plan.s_cols.tobytes(), root_min)
    found = _LU_PLANS.get(key)
    if found is None:
        found = _LU_PLANS[key] = SL.make_lu_plan(plan.keep.size, plan.s_rows, plan.s_cols, root_min)
    return found


def setup_state(
    a,
    x,
    kind="root",
    carrier_refine=CARRIER_REFINE,
    core_refine=CORE_REFINE,
    carrier=None,
    *,
    refined=_refined,
    root_min=0,
):
    """carrier: the carrier solution of another setup that provably solves the same carrier
    system (``_shareproof.same_carrier``); then only this setup's parameters are built."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if carrier is None:
        parameters, qhd, carrier = carrier_stage(a, x, carrier_refine)
    else:
        parameters, qhd = carrier_inputs(a, x)[:2]
    parameters, plan, w = signal_stage(a, parameters, carrier)
    return make_state(a, parameters, qhd, carrier, plan, w, kind, core_refine, refined=refined, root_min=root_min)


def make_state(a, parameters, qhd, carrier, plan, w, kind, core_refine, nv=None, *, refined=_refined, root_min=0):
    u = SC.u_values(plan, w)
    return dict(
        a=a,
        parameters=parameters,
        qhd=qhd,
        carrier=carrier,
        plan=plan,
        w=w,
        u=u,
        s=SC.s_values(plan, u),
        b=SC.rhs(plan, w),
        kind=kind,
        core_refine=int(core_refine),
        refined=refined,
        lu_plan=None if kind == "dense" else lu_plan(plan, root_min),
        nv=nv,
    )


# --------------------------------------------------------------------------- factor / solve
def factor(st):
    """Per sweep row factors of S (stop-gradient input)."""
    if st["kind"] == "dense":
        lu, _, perm = lax.linalg.lu(SC.dense_schur(st["plan"], st["s"]))
        return lu, perm
    lp, mode = st["lu_plan"], SL.level_mode()
    fac = shared(("factor", mode), lp, lambda v: SL.factor(lp, v, mode))
    return vmap(fac)(lax.stop_gradient(st["s"]))


def _solver(st, f, trans):
    if st["kind"] == "dense":
        return lambda x: lu_solve(f[0], f[1], x, trans)
    lp, mode = st["lu_plan"], SL.level_mode()
    sol = shared(("solve", trans, mode), lp, lambda f_, x: SL.solve(lp, f_, x, trans, mode))
    return lambda x: sol(f, x)


def core_solve(st, f, s, b_k):
    """S x = b_K (one sweep row), refined, implicit differentiation with the sparse S."""
    plan, k, refined = st["plan"], st["core_refine"], st["refined"]
    return lax.custom_linear_solve(
        lambda x: C.spmv(plan.s_rows, plan.s_cols, s, x, plan.keep.size),
        b_k,
        solve=refined(_solver(st, f, 0), k),
        transpose_solve=_refined(_solver(st, f, 1), k),
    )


def core_solve_h(st, f, s, c_k):
    """S^H y = c_K (one sweep row), as ``core_solve``."""
    plan, k, refined = st["plan"], st["core_refine"], st["refined"]
    s0 = _solver(st, f, 0)
    return lax.custom_linear_solve(
        lambda x: C.spmv(plan.s_cols, plan.s_rows, jnp.conj(s), x, plan.keep.size),
        c_k,
        solve=refined(_solver(st, f, 2), k),
        transpose_solve=_refined(lambda x: jnp.conj(s0(jnp.conj(x))), k),
    )


def full_solvers(st, f, u):
    """``(solve, solve_h)``: A x = b and A^H y = c on the full signal system (one sweep row),
    each differentiated implicitly with the full sparse A (its entries ``u``).

    The Schur elimination and the factors of S precondition a refinement on the full
    system's compensated residual (``_compensated_jax``): S is formed with rounded products,
    so only a residual of A itself resolves the solution to the last bit."""
    plan = st["plan"]
    fixed = lax.stop_gradient(u)
    s0, s2 = _solver(st, f, 0), _solver(st, f, 2)
    full = CJ.Pattern(plan.u_rows, plan.u_cols, plan.n)
    full_t = full.transposed()

    def pre(r):
        return SC.expand(plan, fixed, s0(SC.rhs_core(plan, fixed, r)), r)

    def pre_h(r):
        return SC.expand_h(plan, fixed, s2(SC.rhs_core_h(plan, fixed, r)), r)

    def conjugated(g):
        return lambda r: jnp.conj(g(jnp.conj(r)))

    def refined(sol, pattern, conj):
        return CJ.refined(sol, lambda r, hi, lo: pattern.residual(fixed, r, hi, lo, conj=conj))

    def solve(b):
        return lax.custom_linear_solve(
            lambda x: C.spmv(plan.u_rows, plan.u_cols, u, x, plan.n),
            b,
            solve=refined(pre, full, False),
            transpose_solve=refined(conjugated(pre_h), full_t, False),
        )

    def solve_h(c):
        return lax.custom_linear_solve(
            lambda x: C.spmv(plan.u_cols, plan.u_rows, jnp.conj(u), x, plan.n),
            c,
            solve=refined(pre_h, full_t, True),
            transpose_solve=refined(conjugated(pre), full, True),
        )

    return solve, solve_h


def noise_plan(a):
    """Noise-source entry plan and the static noise matrix entries."""
    nm = C.static(a["noise_matrix"])
    ep = make_entry_plan(
        a["noise_function_input_indices"],
        a["noise_function_indices"],
        a["noise_output_indices"],
        a["noise_system_matrix_indices"],
        nm.shape,
        _changing(a),
        canonical=True,
    )
    ns = np.array(nm, dtype=np.complex128)
    ns[ep.rows, ep.cols] = 0
    sr, sc = np.nonzero(ns)
    return ep, ns, sr, sc


def solve_signal_and_noise(st, fac):
    """One S^H solve for the detector weights, one S solve with [signal | noise sources]."""
    a, plan = st["a"], st["plan"]
    sel = selections(a, st["qhd"], st["carrier"], st["w"].shape[0])
    ep, ns, sr, sc = noise_plan(a)
    nv = eval_entries(ep, st["parameters"]) if st.get("nv") is None else st["nv"]

    def row(f, u, s, b, selr, nvr):
        if st["core_refine"] >= 2:  # the default: the full system, compensated, until settled
            solve, solve_h = full_solvers(st, f, u)
            weights = solve_h(selr.T)
            sources = C.spmv(sr, sc, ns[sr, sc], weights, plan.n) + C.spmv(ep.rows, ep.cols, nvr, weights, plan.n)
            x = solve(jnp.concatenate([b[:, None], sources], axis=1))
            return x[:, 0], x[:, 1:]
        c = selr.T
        y_k = core_solve_h(st, f, s, SC.rhs_core_h(plan, u, c))
        weights = SC.expand_h(plan, u, y_k, c)
        sources = C.spmv(sr, sc, ns[sr, sc], weights, plan.n) + C.spmv(ep.rows, ep.cols, nvr, weights, plan.n)
        rhs = jnp.concatenate([b[:, None], sources], axis=1)
        x = SC.expand(plan, u, core_solve(st, f, s, SC.rhs_core(plan, u, rhs)), rhs)
        return x[:, 0], x[:, 1:]

    signal, cov = vmap(row)(fac, st["u"], st["s"], st["b"], jnp.swapaxes(sel, 0, 1), nv)
    tmp = jnp.sum(jnp.real(jnp.transpose(cov, (2, 0, 1)) * jnp.conjugate(sel)), axis=2)
    return signal, jnp.sqrt(2 * tmp * UNIT_VACUUM * H_PLANCK * F0 * 0.25)


def solve_signals_shared(states, fac):
    """Signal solutions of setups whose S is identical: one factorisation."""
    s0 = states[0]

    def row(f, us, s, bs):
        if s0["core_refine"] >= 2:
            return [full_solvers(st, f, u)[0](b) for st, u, b in zip(states, us, bs)]
        cols = [SC.rhs_core(st["plan"], u, b) for st, u, b in zip(states, us, bs)]
        x_k = core_solve(s0, f, s, jnp.stack(cols, axis=1))
        return [SC.expand(st["plan"], u, x_k[:, i], b) for i, (st, u, b) in enumerate(zip(states, us, bs))]

    return vmap(row)(fac, [st["u"] for st in states], s0["s"], [st["b"] for st in states])


def simulate_arrays(a, optimized_parameters, kind="root", carrier_refine=CARRIER_REFINE, core_refine=CORE_REFINE):
    """(carrier.T, signal.T, noise) for one built setup, as differometor.simulate.simulate."""
    # Keep the CPU forward pass compact with a loop and a shorter sparse schedule.
    cpu_root = kind == "root" and jax.default_backend() == "cpu"
    st = setup_state(
        a,
        optimized_parameters,
        kind,
        carrier_refine,
        core_refine,
        refined=loop_refined if cpu_root else _refined,
        root_min=_CPU_DROPIN_ROOT_MIN if cpu_root else 0,
    )
    signal, noise = solve_signal_and_noise(st, factor(st))
    return st["carrier"].T, signal.T, noise.squeeze()
