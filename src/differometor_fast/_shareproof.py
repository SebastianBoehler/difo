"""Build-time sharing decisions: static proofs that setups solve the same systems.

``same_s`` (ampl vs freq Schur matrix) backs ``can_share_core``; ``same_carrier`` (any two
setups' carrier systems) backs ``can_share_carrier``.

``uifo.can_share_core`` decides whether one factorisation of S serves both modulation
setups.  Its numerical guard evaluates both systems eagerly at a few points and compares
S bit for bit, which costs ~8 s on a CPU and ~24 s on a GPU (hundreds of one-op compiles).

The two setups differ only in which signal source is modulated: a few parameter values,
the linking functions and the function index of the modulation entries.  ``same_s`` checks
from the build arrays alone that nothing that differs can reach S: every other array that
``_engine.setup_state`` reads is equal, no carrier entry reads a differing (or linked)
parameter, and every signal entry that differs (other function, or a differing parameter
among its inputs) reaches only right-hand-side terms of the Schur plan, never S.  Then
both setups compute S by the same operations on the same values, so S is bitwise identical
and the guard would return True.  When the proof does not go through it returns False and the caller runs the
numerical guard, so the decision is the guard's in every case.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from differometor.utils import sigmoid_bounding

from . import _engine as E
from . import _schur as SC
from ._entries import make_entry_plan

# Arrays that may differ between the setups; everything else setup_state reads must match.
_MAY_DIFFER = (
    "parameters",
    "linked_indices",
    "linking_function_indices",
    "indices_to_link",
    "signal_function_indices",
    "qhd_parameter_indices",
)
_READ = (
    "optimized_parameter_indices",
    "optimized_value_indices",
    "carrier_changing_parameter_indices",
    "carrier_changing_values",
    "carrier_matrix",
    "carrier_function_input_indices",
    "carrier_function_indices",
    "carrier_output_indices",
    "carrier_matrix_indices",
    "signal_changing_parameter_indices",
    "signal_changing_values",
    "signal_matrix",
    "signal_function_input_indices",
    "signal_output_indices",
    "signal_matrix_indices",
    "signal_carrier_placing_indices",
    "signal_carrier_indices",
)


def _equal(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and x.dtype == y.dtype and bool(np.array_equal(x, y))


def same_s(a, f):
    """True when the build arrays ``a`` (ampl) and ``f`` (freq) provably give the same S."""
    if any(k not in a or k not in f or not _equal(a[k], f[k]) for k in _READ):
        return False
    pa, pf = np.asarray(a["parameters"]), np.asarray(f["parameters"])
    if pa.shape != pf.shape:
        return False
    tainted = np.zeros(pa.shape[-1], bool)
    tainted[np.nonzero((pa != pf).any(axis=0))[0]] = True
    for d in (a, f):  # linked outputs may differ: every link target is tainted
        tainted[np.asarray(d["indices_to_link"], np.int64).ravel()] = True
    # the carrier sweep overwrites its columns with carrier_changing_values (equal) after the
    # linking and before any entry reads them; the signal sweep columns come from those rows
    tainted[np.asarray(a["carrier_changing_parameter_indices"], np.int64).ravel()] = False
    cfi = np.asarray(a["carrier_function_input_indices"], np.int64)
    if cfi.size and tainted[cfi].any():
        return False
    sfi = np.asarray(a["signal_function_input_indices"], np.int64)
    fa, ff = np.asarray(a["signal_function_indices"]), np.asarray(f["signal_function_indices"])
    if fa.shape != ff.shape:
        return False
    bad = fa != ff
    if sfi.size:
        bad |= tainted[sfi].reshape(len(fa), -1).any(axis=1)
    # a differing entry may only reach u entries that S does not read (e.g. A_KE couplings of
    # source rows, which enter the right-hand side b_K - A_KE b_E but not S)
    sm = np.asarray(a["signal_matrix"])
    ep = make_entry_plan(
        a["signal_function_input_indices"],
        fa,
        a["signal_output_indices"],
        a["signal_matrix_indices"],
        sm.shape,
        E._changing(a),
    )
    d_rows, *_, plan = E.signal_positions(a, ep, sm, np.asarray(a["carrier_matrix"]).shape[0])
    out = np.asarray(a["signal_output_indices"], np.int64)
    w_bad = np.zeros(len(d_rows), bool)  # updated entries, then the carrier-placed static ones
    if out.size:
        w_bad[: out.shape[1]] = bad[out[0]]
    u_bad = np.concatenate([np.zeros(plan.u_static.size, bool), w_bad[plan.a_sel]])
    read = np.concatenate([plan.direct[0], plan.product[0], plan.product[1]]).astype(np.int64)
    return bool(not u_bad[read].any())


# ------------------------------------------------------------------ carrier
_CARRIER_EQUAL = (
    "carrier_matrix",
    "carrier_function_indices",
    "carrier_output_indices",
    "carrier_matrix_indices",
    "carrier_changing_values",
)


def _sources(d):
    """What each parameter slot holds when the carrier entries read it (``carrier_inputs``
    order: optimised values, then linking, then the carrier sweep), as hashable tokens."""
    p0 = np.asarray(d["parameters"])[0]
    opt = dict(
        zip(
            np.asarray(d["optimized_parameter_indices"]).ravel().tolist(),
            np.asarray(d["optimized_value_indices"]).ravel().tolist(),
        )
    )

    def pre(i):
        return ("x", opt[i]) if i in opt else ("c", complex(p0[i]))

    src = {}
    for t, li, fn in zip(
        *(np.asarray(d[k]).ravel().tolist() for k in ("indices_to_link", "linked_indices", "linking_function_indices"))
    ):
        src[t] = ("link", fn, pre(li))
    for j, i in enumerate(np.asarray(d["carrier_changing_parameter_indices"]).ravel().tolist()):
        src[i] = ("sweep", j)
    return lambda i: src[i] if i in src else pre(i)


def same_carrier(a, b):
    """True when the build arrays ``a`` and ``b`` (two setups of one design, possibly with
    different parameter layouts) provably give the same carrier system: equal carrier
    structure and functions, and every input of every carrier entry holds the same value
    (the same constant, optimised coordinate, linked value or sweep value) in both."""
    if any(k not in a or k not in b or not _equal(a[k], b[k]) for k in _CARRIER_EQUAL):
        return False
    fa, fb = (np.asarray(d["carrier_function_input_indices"], np.int64) for d in (a, b))
    if fa.shape != fb.shape:
        return False
    sa, sb = _sources(a), _sources(b)
    return all(sa(i) == sb(j) for i, j in zip(fa.ravel().tolist(), fb.ravel().tolist()))


# ------------------------------------------------------------------ build-time decisions
def can_share_core(problem, n_checks=3, seed=12345):
    """Build-time guard: the ampl and freq setups have identical Schur structure and
    bitwise-identical S at ``n_checks`` random points, so one factorisation serves both.
    (When it fails, both are factorised separately; results are exact either way.)
    The static proof ``_shareproof.same_s`` decides first, without evaluating anything; the
    numerical check runs only when the proof does not go through."""
    if hasattr(problem, "_fast_share_core"):
        return problem._fast_share_core
    if same_s(problem._ampl_arrays, problem._freq_arrays):  # static proof: S is the same, no evaluation
        problem._fast_share_core = True
        return True
    from ._cache import default_reference_cache, memo_bool

    # the arrays setup_state reads (noise_* and the initial optimized_parameters are not read,
    # and differometor orders some of them by Python's string hash)
    arrays = [
        x
        for d in (problem._ampl_arrays, problem._freq_arrays)
        for k, v in sorted(d.items())
        if not k.startswith("noise_") and k != "optimized_parameters"
        for x in (k, np.asarray(v))
    ]
    ok = memo_bool(
        "share_core",
        [n_checks, seed, np.asarray(problem.bounds), *arrays],
        lambda: _share_check(problem, n_checks, seed),
        disk=default_reference_cache() or None,
    )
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
        same_plan = (
            pa.n == pf.n
            and np.array_equal(pa.keep, pf.keep)
            and np.array_equal(pa.s_rows, pf.s_rows)
            and np.array_equal(pa.s_cols, pf.s_cols)
        )
        if not (
            same_plan
            and np.array_equal(
                np.asarray(jax.device_get(SC.dense_schur(pa, sa["s"]))),
                np.asarray(jax.device_get(SC.dense_schur(pf, sf["s"]))),
            )
        ):
            ok = False
            break
    return ok


def can_share_carrier(problem):
    """Build-time decision: the q, ampl and freq setups provably solve the same carrier
    system (``same_carrier``), so one carrier solve serves all three (static, no evaluation)."""
    if not hasattr(problem, "_fast_share_carrier"):
        q, a, f = dict(problem._q_arrays), dict(problem._ampl_arrays), dict(problem._freq_arrays)
        problem._fast_share_carrier = bool(same_carrier(q, a) and same_carrier(q, f))
    return problem._fast_share_carrier
