"""Joint component evaluation across the q, ampl and freq setups of one design.

The three modulation setups of a UIFO design evaluate largely the same component
functions on the same parameters, and each setup evaluates its carrier, signal and
noise entries separately: ~800 small component kernels per call on a GPU.
``setup_states`` builds the same per-setup states as ``_engine.setup_state``, but
evaluates every entry of all setups with one call per component function
(``_entries.eval_entries_many``).  Per element the inputs and the arithmetic are those
of the separate evaluation.  Enabled with ``set_joint_entries(True)``.
"""

from __future__ import annotations

from . import _engine as E
from ._entries import eval_entries_many

_STATE = {"enabled": False}


def set_joint_entries(enabled: bool) -> bool:
    """Evaluate the component entries of all setups jointly in cores built afterwards."""
    old = _STATE["enabled"]
    _STATE["enabled"] = bool(enabled)
    return old


def joint_entries_enabled() -> bool:
    return _STATE["enabled"]


def setup_states(
    dicts,
    x,
    kind="root",
    carrier_refine=E.CARRIER_REFINE,
    core_refine=E.CORE_REFINE,
    noise=(True, False, False),
    finish=None,
    share_carrier=False,
):
    """``[E.setup_state(a, x, kind, ...) for a in dicts]`` with joint entry evaluation;
    ``noise[i]``: also precompute the noise-source entries of setup i (``st["nv"]``).
    ``finish(a, parameters, qhd, carrier, plan, w, nv=...)`` builds each state (default:
    the v1 state for ``kind`` / ``core_refine``; the round-3 engines pass their own).
    share_carrier: every setup reuses the carrier solution of the first one (only when
    ``_shareproof.same_carrier`` holds for them)."""
    if kind not in E.KINDS:
        raise ValueError(f"kind must be one of {E.KINDS}, got {kind!r}")
    if finish is None:

        def finish(*args, nv):
            return E.make_state(*args, kind, core_refine, nv=nv)

    pre, jobs = [], []
    for i, (a, want_noise) in enumerate(zip(dicts, noise)):
        pc, qhd, epc, cm = E.carrier_inputs(a, x)
        ps, eps, sm = E.signal_inputs(a, pc)
        jobs += ([] if share_carrier and i else [(epc, pc)]) + [(eps, ps)]
        if want_noise:
            jobs.append((E.noise_plan(a)[0], ps))
        pre.append((a, pc, qhd, epc, cm, ps, eps, sm, want_noise))
    vals = iter(eval_entries_many(jobs))
    states, carrier = [], None
    for a, pc, qhd, epc, cm, ps, eps, sm, want_noise in pre:
        if not (share_carrier and states):
            _, _, carrier = E.carrier_solve(a, pc, qhd, epc, cm, carrier_refine, w=next(vals))
        vs = next(vals)
        nv = next(vals) if want_noise else None
        parameters, plan, w = E.signal_finish(a, ps, eps, sm, carrier, v=vs)
        states.append(finish(a, parameters, qhd, carrier, plan, w, nv=nv))
    return states
