"""Round-3 engine variants (opt-in; the v1 engine in ``_engine`` is unchanged and the default).

Same model and the same carrier / signal stages as v1 (imported from ``_engine``); the
variants change how the Schur system S is factorised and solved:

* ``root_min``      dense root block at least this wide (fewer sequential sparse levels);
* ``scan``          factor and triangular solves as ``lax.scan`` over padded level tables
                    (elementwise form) instead of unrolled per-level code;
* ``solve``         "levels" (v1: level-scheduled triangular solves for every solve) or
                    "inverse" (S^-1 formed once per factorisation from the sparse LU with an
                    n-column solve; every later solve, refinement step and implicit-diff
                    transpose is one dense batched mat-vec);
* ``lowp``          "none" | "factor" (LU in complex64) | "inverse" (S^-1 stored in complex64);
                    the float64 refinement (residual with the exact sparse S) restores
                    accuracy; right-hand sides are scaled per column before the cast;
* ``core_refine``   fixed refinement steps; ``adaptive=True`` turns them into a while loop
                    that stops when the correction is below 4 eps of the solution (at most
                    ``core_refine`` steps, at least one);
* ``carrier_refine`` as v1; ``level_mode`` "auto" | "concat" | "elementwise".
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np
from jax import lax, vmap

from . import _engine as E1
from . import _indexing as C
from . import _schur as SC
from . import _sparselu3 as SL3
from ._entries import eval_entries
from ._lru import LRU


@dataclass(frozen=True)
class Config:
    name: str = "custom"
    carrier_refine: int = 3
    core_refine: int = 2
    adaptive: bool = False
    level_mode: str = "auto"
    root_min: int = 0
    scan: bool = False
    solve: str = "levels"  # levels | inverse
    lowp: str = "none"  # none | factor | inverse


PRESETS = {
    "r3-coef": Config("r3-coef"),
    "r3-concat": Config("r3-concat", level_mode="concat"),
    "r3-scan": Config("r3-scan", scan=True),
    "r3-root32": Config("r3-root32", root_min=32),
    "r3-root64": Config("r3-root64", root_min=64),
    "r3-root96": Config("r3-root96", root_min=96),
    "r3-root128": Config("r3-root128", root_min=128),
    "r3-refine1": Config("r3-refine1", core_refine=1),
    "r3-adaptive": Config("r3-adaptive", core_refine=3, adaptive=True),
    "r3-lu32": Config("r3-lu32", lowp="factor", core_refine=3),
    "r3-inv": Config("r3-inv", solve="inverse"),
    "r3-inv-root32": Config("r3-inv-root32", solve="inverse", root_min=32),
    "r3-inv-root96": Config("r3-inv-root96", solve="inverse", root_min=96),
    "r3-inv32": Config("r3-inv32", solve="inverse", lowp="inverse", core_refine=3),
    "r3-inv-scan": Config("r3-inv-scan", solve="inverse", scan=True, root_min=32),
}
_PLANS = LRU(16)


def get_config(engine):
    if isinstance(engine, Config):
        return engine
    if engine in PRESETS:
        return PRESETS[engine]
    raise ValueError(f"unknown engine {engine!r}; presets: {sorted(PRESETS)}")


def _lu_plan(plan, cfg):
    key = (plan.keep.size, plan.s_rows.tobytes(), plan.s_cols.tobytes(), cfg.root_min, cfg.scan)
    found = _PLANS.get(key)
    if found is None:
        lp = SL3.make_lu_plan(plan.keep.size, plan.s_rows, plan.s_cols, cfg.root_min)
        found = _PLANS[key] = (lp, SL3.scan_tables(lp) if cfg.scan else None)
    return found


def setup_state(a, x, cfg: Config):
    parameters, qhd, carrier = E1.carrier_stage(a, x, cfg.carrier_refine)
    parameters, plan, w = E1.signal_stage(a, parameters, carrier)
    return make_state(a, parameters, qhd, carrier, plan, w, cfg)


def make_state(a, parameters, qhd, carrier, plan, w, cfg, nv=None):
    u = SC.u_values(plan, w)
    lp, tables = _lu_plan(plan, cfg)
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
        cfg=cfg,
        lu_plan=lp,
        tables=tables,
        nv=nv,
    )


# --------------------------------------------------------------------------- factor / solve
def _mode(cfg):
    return "elementwise" if cfg.scan else cfg.level_mode


def factor(st):
    """Per sweep row: sparse factors, or (factors, S^-1) for solve="inverse"."""
    cfg, lp, tab = st["cfg"], st["lu_plan"], st["tables"]
    s = lax.stop_gradient(st["s"])
    if cfg.lowp == "factor":
        s = s.astype(jnp.complex64)

    def one(v):
        f = SL3.factor(lp, v, _mode(cfg), tab)
        if cfg.solve != "inverse":
            return f
        inv = SL3.solve(lp, f, jnp.eye(lp.n, dtype=v.dtype), 0, _mode(cfg), tab)
        return inv.astype(jnp.complex64) if cfg.lowp == "inverse" else inv

    return vmap(one)(s)


def _scaled(sol, dtype):
    """Run ``sol`` in ``dtype`` on a column-scaled right-hand side, return complex128."""

    def f(x):
        m = jnp.max(jnp.abs(x), axis=0, keepdims=True)
        m = jnp.where(m > 0, m, 1.0)
        return sol((x / m).astype(dtype)).astype(jnp.complex128) * m

    return f


def _solver(st, f, trans):
    cfg = st["cfg"]
    if cfg.solve == "inverse":
        # one stored S^-1 serves all three; no transposed or conjugated copy is materialised
        sol = {
            0: lambda x: f @ x,
            1: lambda x: jnp.einsum("ij,i...->j...", f, x),
            2: lambda x: jnp.conj(jnp.einsum("ij,i...->j...", f, jnp.conj(x))),
        }[trans]
        return _scaled(sol, jnp.complex64) if cfg.lowp == "inverse" else sol
    sol = lambda x: SL3.solve(st["lu_plan"], f, x, trans, _mode(cfg), st["tables"])  # noqa: E731
    return _scaled(sol, jnp.complex64) if cfg.lowp == "factor" else sol


def _refined(sol, cfg):
    steps = cfg.core_refine
    if not cfg.adaptive:
        return E1._refined(sol, steps)

    def solve(matvec, b):
        x = sol(b)

        def cond(c):
            i, _, d = c
            return (i < steps) & (d > 4 * np.finfo(np.float64).eps)

        def body(c):
            i, x, _ = c
            dx = sol(b - matvec(x))
            d = jnp.max(jnp.abs(dx)) / jnp.maximum(jnp.max(jnp.abs(x)), 1e-300)
            return i + 1, x + dx, d

        return lax.while_loop(cond, body, (0, x, jnp.inf))[1]

    return solve


def core_solve(st, f, s, b_k):
    plan, cfg = st["plan"], st["cfg"]
    return lax.custom_linear_solve(
        lambda x: C.spmv(plan.s_rows, plan.s_cols, s, x, plan.keep.size),
        b_k,
        solve=_refined(_solver(st, f, 0), cfg),
        transpose_solve=_refined(_solver(st, f, 1), cfg),
    )


def core_solve_h(st, f, s, c_k):
    plan, cfg = st["plan"], st["cfg"]
    s0 = _solver(st, f, 0)
    return lax.custom_linear_solve(
        lambda x: C.spmv(plan.s_cols, plan.s_rows, jnp.conj(s), x, plan.keep.size),
        c_k,
        solve=_refined(_solver(st, f, 2), cfg),
        transpose_solve=_refined(lambda x: jnp.conj(s0(jnp.conj(x))), cfg),
    )


def solve_signal_and_noise(st, fac):
    a, plan = st["a"], st["plan"]
    sel = E1.selections(a, st["qhd"], st["carrier"], st["w"].shape[0])
    ep, ns, sr, sc = E1.noise_plan(a)
    nv = eval_entries(ep, st["parameters"]) if st.get("nv") is None else st["nv"]

    def row(f, u, s, b, selr, nvr):
        c = selr.T
        y_k = core_solve_h(st, f, s, SC.rhs_core_h(plan, u, c))
        weights = SC.expand_h(plan, u, y_k, c)
        sources = C.spmv(sr, sc, ns[sr, sc], weights, plan.n) + C.spmv(ep.rows, ep.cols, nvr, weights, plan.n)
        rhs = jnp.concatenate([b[:, None], sources], axis=1)
        x = SC.expand(plan, u, core_solve(st, f, s, SC.rhs_core(plan, u, rhs)), rhs)
        return x[:, 0], x[:, 1:]

    signal, cov = vmap(row)(fac, st["u"], st["s"], st["b"], jnp.swapaxes(sel, 0, 1), nv)
    tmp = jnp.sum(jnp.real(jnp.transpose(cov, (2, 0, 1)) * jnp.conjugate(sel)), axis=2)
    return signal, jnp.sqrt(2 * tmp * E1.UNIT_VACUUM * E1.H_PLANCK * E1.F0 * 0.25)


def solve_signals_shared(states, fac):
    s0 = states[0]

    def row(f, us, s, bs):
        cols = [SC.rhs_core(st["plan"], u, b) for st, u, b in zip(states, us, bs)]
        x_k = core_solve(s0, f, s, jnp.stack(cols, axis=1))
        return [SC.expand(st["plan"], u, x_k[:, i], b) for i, (st, u, b) in enumerate(zip(states, us, bs))]

    return vmap(row)(fac, [st["u"] for st in states], s0["s"], [st["b"] for st in states])


def simulate_arrays(a, optimized_parameters, cfg: Config):
    st = setup_state(a, optimized_parameters, cfg)
    signal, noise = solve_signal_and_noise(st, factor(st))
    return st["carrier"].T, signal.T, noise.squeeze()


__all__ = ["Config", "PRESETS", "get_config", "replace", "simulate_arrays"]


def make_eval_core3(problem, engine, share_core=None, allow_unverified=False, joint_entries=None):
    import jax.numpy as jnp
    from differometor.utils import calculate_powers, calculate_sensitivities

    from . import _engine3 as E3
    from . import _joint as J
    from .uifo import can_share_core, check_problem_scope

    cfg = E3.get_config(engine)
    joint = J.joint_entries_enabled() if joint_entries is None else bool(joint_entries)
    check_problem_scope(problem, allow_unverified, "r3")
    if share_core is None:
        share_core = can_share_core(problem)
    qa, aa, fa = dict(problem._q_arrays), dict(problem._ampl_arrays), dict(problem._freq_arrays)
    qm, am, fm = problem._q_metadata, problem._ampl_metadata, problem._freq_metadata

    def eval_core(x):
        if joint:
            sq, sa, sf = J.setup_states(
                (qa, aa, fa),
                x,
                carrier_refine=cfg.carrier_refine,
                finish=lambda *args, nv: E3.make_state(*args, cfg, nv=nv),
            )
        else:
            sq, sa, sf = (E3.setup_state(d, x, cfg) for d in (qa, aa, fa))
        signal_q, noise_q = E3.solve_signal_and_noise(sq, E3.factor(sq))
        if share_core:
            signal_a, signal_f = E3.solve_signals_shared([sa, sf], E3.factor(sa))
        else:
            (signal_a,), (signal_f,) = (E3.solve_signals_shared([s], E3.factor(s)) for s in (sa, sf))
        noise_q = noise_q.squeeze()
        unused = jnp.zeros_like(noise_q)
        results = [
            (sq["carrier"].T, signal_q.T, noise_q, *qm),
            (sa["carrier"].T, signal_a.T, unused, *am),
            (sf["carrier"].T, signal_f.T, unused, *fm),
        ]
        sens = calculate_sensitivities(
            results, problem._sensitivity_function, problem._frequencies, problem._homodyne, problem._signal_floor
        )
        powers = calculate_powers(sq["carrier"].T, *qm)
        loss, penalty, violations = problem._calculate_loss(sens, problem._target_sensitivities, powers)
        return powers, loss, penalty, violations

    eval_core.info = dict(
        engine=cfg.name,
        config=repr(cfg),
        kind="root",
        share_core=bool(share_core),
        carrier_refine=cfg.carrier_refine,
        core_refine=cfg.core_refine,
        joint_entries=joint,
    )
    return eval_core
