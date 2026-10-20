"""The fast core as the evaluation core of dfbench's ``UIFOProblem`` / ``Objective``.

The swap happens *below* the Objective.  ``patch_uifo_problem(problem)`` sets the instance
attribute ``problem._eval_core`` (shadowing ``UIFOProblem._eval_core``) with the same
signature and return tuple ``(powers, loss, penalty, violations)`` in bounded x, then calls
``problem._build_objective_function()``, i.e. dfbench's own code re-jits
``objective_function`` / ``objective_function_aux`` around the fast core.  An Objective
built afterwards therefore runs unmodified dfbench code for space mapping, logging, the
budget clock, warmups, ``vmap_*`` methods, aux histories and ``set_penalty_fn`` (which
re-runs ``_build_objective_function`` and keeps the fast core).
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from differometor.utils import calculate_powers, calculate_sensitivities, sigmoid_bounding

from . import _engine as E
from . import _schur as SC
from .simulate import check_scope

VERIFIED_SIZE = 3  # the original verified configuration (kept for callers that read these)
VERIFIED_FREQUENCIES = 50


class VerifiedConfig(NamedTuple):
    """One configuration the backend has passed the parity protocol on."""
    size: int
    grid: str  # a ``differometor_fast.grids`` id
    sensitivity: str  # differometor.utils function name
    kinds: tuple  # engines that passed there: "root", "dense", "auto" (screen), "r3" (round-3 presets)
    evidence: str  # where the parity record lives


# The registry.  A (size, grid, sensitivity) enters only after the CPU parity protocol
# (engine vs refined reference: loss <= 1e-12, grad <= 1e-9 relative, or within 10x the
# conditioning floor; identical feasibility) passed on random, saturated and deep-design
# points, and only for the engines (``kinds``) that passed.  Additions append; the
# default entry stays first.
ALL_KINDS = ("root", "dense", "auto", "r3")
_SENS = "sensitivity_qamplfreq_noise"
_BANDS = "docs/bands.md (CPU band parity, 2026-10-18)"
# GraviTune bands whose lowest frequency is >= 20 Hz: every engine passed.
_ROOT_BANDS = ("broadband", "supernova", "post_merger", "narrow_post_merger",
               *(f"continuous_{i}" for i in range(2, 11)),
               "29_166", "166_954", "954_5500", "1379_2753", "2753_4126", "4126_5500")
# Bands reaching down to <= 10 Hz: only the dense fallback passed.  The static-pivot root
# engine lost up to 46 % of the loss at a deep design of the weak topology 2140138500
# (pivot growth up to 2e13), which the health screen did not flag (docs/bands.md).
_DENSE_ONLY_BANDS = ("cosmology", "continuous_1", "4_8", "5_10", "5_29", "5_1379", "6_1000")
VERIFIED_CONFIGS = (
    VerifiedConfig(3, "dfbench:broadband", _SENS, ALL_KINDS, "README.md (CPU parity, A100 GPU parity)"),
    *(VerifiedConfig(3, f"gravitune:{b}", _SENS, ("root", "dense", "auto"), _BANDS) for b in _ROOT_BANDS),
    *(VerifiedConfig(3, f"gravitune:{b}", _SENS, ("dense",), _BANDS) for b in _DENSE_ONLY_BANDS),
)


def verified_config(problem):
    """The registry entry matching ``problem``, or None."""
    from .grids import identify_grid
    size = getattr(problem, "_size", None)
    grid = identify_grid(getattr(problem, "_frequencies", []))
    sens = getattr(getattr(problem, "_sensitivity_function", None), "__name__", None)
    for cfg in VERIFIED_CONFIGS:
        if (cfg.size, cfg.grid, cfg.sensitivity) == (size, grid, sens):
            return cfg
    return None


def check_problem_scope(problem, allow_unverified=False, kind=None):
    """Raise NotImplementedError unless ``problem`` matches a ``VERIFIED_CONFIGS`` entry
    (and, when ``kind`` is given, that entry lists the engine ``kind``)."""
    from dfbench.problems.uifo.uifo_problem import UIFOProblem
    from differometor.utils import sensitivity_qamplfreq_noise

    from .grids import identify_grid

    problems = []
    if not isinstance(problem, UIFOProblem):
        problems.append(f"problem type {type(problem).__name__} (expected UIFOProblem)")
    elif getattr(problem, "_size", None) != VERIFIED_SIZE:
        problems.append(f"size {getattr(problem, '_size', None)} (verified: {VERIFIED_SIZE})")
    if len(np.ravel(np.asarray(getattr(problem, "_frequencies", [])))) != VERIFIED_FREQUENCIES:
        problems.append(f"n_frequencies != {VERIFIED_FREQUENCIES}")
    if getattr(problem, "_sensitivity_function", None) is not sensitivity_qamplfreq_noise:
        # the core skips ampl/freq noise, which only sensitivity_qamplfreq_noise ignores
        raise NotImplementedError("only sensitivity_qamplfreq_noise is supported")
    if not problems:
        cfg = verified_config(problem)
        grid = identify_grid(problem._frequencies) or "a custom grid"
        if cfg is None:
            verified = sorted({c.grid for c in VERIFIED_CONFIGS if c.size == problem._size})
            problems.append(f"frequency grid {grid} (verified grids: {', '.join(verified)})")
        elif kind is not None and kind not in cfg.kinds:
            problems.append(f"kind {kind!r} on frequency grid {grid} (verified there: {', '.join(cfg.kinds)})")
    if problems:
        msg = "differometor_fast is verified on size-3 UIFO with 50 frequencies; got " + ", ".join(problems)
        if not allow_unverified:
            raise NotImplementedError(msg + " (pass allow_unverified=True to run anyway, then check parity)")
        warnings.warn(msg, stacklevel=3)
    for arrays in (problem._q_arrays, problem._ampl_arrays, problem._freq_arrays):
        check_scope(arrays, allow_unverified)


def can_share_core(problem, n_checks=3, seed=12345):
    """Build-time guard: the ampl and freq setups have identical Schur structure and
    bitwise-identical S at ``n_checks`` random points, so one factorisation serves both.
    (When it fails, both are factorised separately; results are exact either way.)"""
    if hasattr(problem, "_fast_share_core"):
        return problem._fast_share_core
    from ._cache import default_reference_cache, memo_bool
    arrays = [x for d in (problem._ampl_arrays, problem._freq_arrays) for k, v in sorted(d.items())
              for x in (k, np.asarray(v))]
    ok = memo_bool("share_core", [n_checks, seed, np.asarray(problem.bounds), *arrays],
                   lambda: _share_check(problem, n_checks, seed), disk=default_reference_cache() or None)
    problem._fast_share_core = ok
    return ok


def _share_check(problem, n_checks, seed):
    rng = np.random.default_rng(seed)
    ok = True
    for _ in range(n_checks):
        x = sigmoid_bounding(jnp.asarray(rng.normal(0.0, 2.0, problem.n_params)), problem.bounds)
        sa = E.setup_state(dict(problem._ampl_arrays), x, "dense")
        sf = E.setup_state(dict(problem._freq_arrays), x, "dense")
        pa, pf = sa["plan"], sf["plan"]
        same_plan = (pa.n == pf.n and np.array_equal(pa.keep, pf.keep)
                     and np.array_equal(pa.s_rows, pf.s_rows) and np.array_equal(pa.s_cols, pf.s_cols))
        if not (same_plan and np.array_equal(np.asarray(jax.device_get(SC.dense_schur(pa, sa["s"]))),
                                             np.asarray(jax.device_get(SC.dense_schur(pf, sf["s"]))))):
            ok = False
            break
    return ok


def make_eval_core(problem, kind="root", share_core=None, carrier_refine=E.CARRIER_REFINE,
                   core_refine=E.CORE_REFINE, allow_unverified=False, engine="v1"):
    """Fast replacement of ``UIFOProblem._eval_core``: x (bounded) -> (powers, loss, penalty,
    violations).  The penalty function and targets are read from ``problem`` at trace time.

    engine: "v1" (default; ``kind``/``carrier_refine``/``core_refine`` apply) or a round-3
    preset name / ``_engine3.Config`` (experimental, root LU only; its own refinement settings)."""
    if engine not in (None, "v1"):
        return _make_eval_core3(problem, engine, share_core, allow_unverified)
    if kind not in E.KINDS:
        raise ValueError(f"kind must be one of {E.KINDS}, got {kind!r}")
    check_problem_scope(problem, allow_unverified, kind)
    if share_core is None:
        share_core = can_share_core(problem)
    qa, aa, fa = dict(problem._q_arrays), dict(problem._ampl_arrays), dict(problem._freq_arrays)
    qm, am, fm = problem._q_metadata, problem._ampl_metadata, problem._freq_metadata

    def eval_core(x):
        sq, sa, sf = (E.setup_state(d, x, kind, carrier_refine, core_refine) for d in (qa, aa, fa))
        signal_q, noise_q = E.solve_signal_and_noise(sq, E.factor(sq))
        if share_core:
            signal_a, signal_f = E.solve_signals_shared([sa, sf], E.factor(sa))
        else:
            (signal_a,), (signal_f,) = (E.solve_signals_shared([s], E.factor(s)) for s in (sa, sf))
        noise_q = noise_q.squeeze()
        unused = jnp.zeros_like(noise_q)  # ampl/freq noise is never read by sensitivity_qamplfreq_noise
        results = [(sq["carrier"].T, signal_q.T, noise_q, *qm),
                   (sa["carrier"].T, signal_a.T, unused, *am),
                   (sf["carrier"].T, signal_f.T, unused, *fm)]
        sens = calculate_sensitivities(results, problem._sensitivity_function, problem._frequencies,
                                       problem._homodyne, problem._signal_floor)
        powers = calculate_powers(sq["carrier"].T, *qm)
        loss, penalty, violations = problem._calculate_loss(sens, problem._target_sensitivities, powers)
        return powers, loss, penalty, violations

    eval_core.info = dict(kind=kind, share_core=bool(share_core), carrier_refine=int(carrier_refine),
                          core_refine=int(core_refine))
    return eval_core


def _make_eval_core3(problem, engine, share_core=None, allow_unverified=False):
    from . import _engine3 as E3
    cfg = E3.get_config(engine)
    check_problem_scope(problem, allow_unverified, "r3")
    if share_core is None:
        share_core = can_share_core(problem)
    qa, aa, fa = dict(problem._q_arrays), dict(problem._ampl_arrays), dict(problem._freq_arrays)
    qm, am, fm = problem._q_metadata, problem._ampl_metadata, problem._freq_metadata

    def eval_core(x):
        sq, sa, sf = (E3.setup_state(d, x, cfg) for d in (qa, aa, fa))
        signal_q, noise_q = E3.solve_signal_and_noise(sq, E3.factor(sq))
        if share_core:
            signal_a, signal_f = E3.solve_signals_shared([sa, sf], E3.factor(sa))
        else:
            (signal_a,), (signal_f,) = (E3.solve_signals_shared([s], E3.factor(s)) for s in (sa, sf))
        noise_q = noise_q.squeeze()
        unused = jnp.zeros_like(noise_q)
        results = [(sq["carrier"].T, signal_q.T, noise_q, *qm),
                   (sa["carrier"].T, signal_a.T, unused, *am),
                   (sf["carrier"].T, signal_f.T, unused, *fm)]
        sens = calculate_sensitivities(results, problem._sensitivity_function, problem._frequencies,
                                       problem._homodyne, problem._signal_floor)
        powers = calculate_powers(sq["carrier"].T, *qm)
        loss, penalty, violations = problem._calculate_loss(sens, problem._target_sensitivities, powers)
        return powers, loss, penalty, violations

    eval_core.info = dict(engine=cfg.name, config=repr(cfg), kind="root", share_core=bool(share_core),
                          carrier_refine=cfg.carrier_refine, core_refine=cfg.core_refine)
    return eval_core


def patch_uifo_problem(problem, kind="root", *, share_core=None, carrier_refine=E.CARRIER_REFINE,
                       core_refine=E.CORE_REFINE, screen_kwargs=None, allow_unverified=False, engine="v1"):
    """Swap the evaluation core of a ``UIFOProblem`` in place and return the problem.

    kind: "root" (default engine), "dense" (dense pivoted LU fallback) or "auto" (run the
    build-time health screen, ``health.screen``, and use "dense" when it flags the
    topology; about 3 minutes on a CPU; on a grid verified for "dense" only it picks
    "dense" without screening).  The chosen settings are stored in
    ``problem._fast_info``.
    """
    if "_eval_core" in vars(problem):
        raise RuntimeError("a fast core is already installed on this problem")
    info = {"requested_kind": kind}
    check_problem_scope(problem, allow_unverified)
    cfg = verified_config(problem)
    if kind == "auto" and cfg is not None and "auto" not in cfg.kinds and "dense" in cfg.kinds:
        kind = "dense"  # the registry says the screen is not sufficient on this grid
        info["auto_resolved"] = "registry: dense only on this grid"
    if kind == "auto":
        from .health import screen
        rep = screen(problem, carrier_refine=carrier_refine, **(screen_kwargs or {}))
        info["screen"] = rep
        kind = "root" if rep["ok"] else "dense"
        if share_core is None and not rep["share_core"]:
            share_core = False
    core = make_eval_core(problem, kind, share_core, carrier_refine, core_refine, allow_unverified, engine)
    info.update(core.info)
    problem._eval_core = core  # instance attribute shadows UIFOProblem._eval_core
    problem._build_objective_function()  # dfbench re-jits objective_function(_aux) around it
    problem._fast_info = info
    return problem


_VMAP_ATTRS = ("_vmap_func", "_vmap_value_and_grad_func", "_vmap_grad_func", "_vmap_hessian_func",
               "_vmap_value_grad_and_hessian_func", "_vmap_func_aux", "_vmap_value_and_grad_aux_func")


def jit_objective_vmaps(obj):
    """Compile a dfbench ``Objective``'s batched methods as ``jit(vmap(f))``.

    dfbench binds them as ``vmap(jit(f))``. Called eagerly, that re-batches the whole
    jaxpr in Python on every call, which costs ~16 ms at batch 1 and ~23 ms at batch 2 for
    the UIFO objective on CPU (``scripts/bench_round3.py --stages wrapper``). Wrapping the
    same functions in ``jax.jit`` moves that work to compile time. The math, logging,
    histories and the Objective's class are unchanged. The wrapping is re-applied whenever
    dfbench rebinds its functions (``set_space_mode``, ``set_penalty_fn``, loading run
    data). Each batch size still compiles once; warm it up before ``start_logging``.
    Returns ``obj``.
    """
    bind = type(obj)._bind_evaluation_functions

    def rebind():
        bind(obj)
        for name in _VMAP_ATTRS:
            f = getattr(obj, name, None)
            if f is not None:
                setattr(obj, name, jax.jit(f))

    obj._bind_evaluation_functions = rebind  # instance attribute shadows the method
    rebind()
    obj._fast_jit_vmaps = True
    return obj


def resolve_grid(band=None, frequency_grid=None):
    """Grid id for ``band`` (a GraviTune range name such as ``"post_merger"`` or ``"29_166"``)
    or ``frequency_grid`` (a ``differometor_fast.grids`` id); default: dfbench's grid."""
    from .grids import DEFAULT_GRID, grid_ids
    if band is not None and frequency_grid is not None:
        raise ValueError("pass band or frequency_grid, not both")
    gid = f"gravitune:{band}" if band is not None else (frequency_grid or DEFAULT_GRID)
    if gid not in grid_ids():
        raise KeyError(f"unknown band/grid {gid!r}; known: {grid_ids()}")
    return gid


def make_fast_problem(topology_seed=None, kind="root", *, share_core=None, carrier_refine=E.CARRIER_REFINE,
                      core_refine=E.CORE_REFINE, allow_unverified=False, engine="v1", band=None,
                      frequency_grid=None, **problem_kwargs):
    """``UIFOProblem(size=3, topology_seed=..., **problem_kwargs)`` with the fast core.

    band: a GraviTune range name (``"post_merger"``, ``"supernova"``, ``"29_166"``, ...;
    ``"broadband"`` is GraviTune's float32 20-5000 Hz grid).  frequency_grid: a
    ``differometor_fast.grids`` id instead.  Default (neither): dfbench's own grid and the
    plain ``UIFOProblem``, i.e. the original verified configuration.  On a band verified for
    the dense fallback only, pass ``kind="dense"`` (or ``"auto"``)."""
    from .grids import make_uifo_problem
    problem_kwargs.setdefault("size", VERIFIED_SIZE)
    prob = make_uifo_problem(resolve_grid(band, frequency_grid), topology_seed=topology_seed, **problem_kwargs)
    return patch_uifo_problem(prob, kind, share_core=share_core, carrier_refine=carrier_refine,
                              core_refine=core_refine, allow_unverified=allow_unverified, engine=engine)


def make_fast_objective(topology_seed, *, kind="root", band=None, frequency_grid=None, problem_kwargs=None,
                        share_core=None, carrier_refine=E.CARRIER_REFINE, core_refine=E.CORE_REFINE,
                        allow_unverified=False, engine="v1", jit_vmaps=False, **objective_kwargs):
    """A genuine ``dfbench.Objective`` over ``UIFOProblem(size=3, topology_seed=...)`` whose
    evaluation core is the fast backend.  ``objective_kwargs`` go to ``Objective``;
    ``band`` / ``frequency_grid`` pick a verified grid as in ``make_fast_problem``.
    ``jit_vmaps=True`` also applies ``jit_objective_vmaps`` (removes dfbench's per-call
    re-batching overhead of the ``vmap_*`` methods)."""
    from dfbench import Objective
    prob = make_fast_problem(topology_seed, kind, share_core=share_core, carrier_refine=carrier_refine,
                             core_refine=core_refine, allow_unverified=allow_unverified, engine=engine,
                             band=band, frequency_grid=frequency_grid, **(problem_kwargs or {}))
    obj = Objective(prob, **objective_kwargs)
    return jit_objective_vmaps(obj) if jit_vmaps else obj
