"""``simulate`` and the run functions (as in ``differometor.simulate``), and ``fast_simulate``:
``simulate`` with engine options."""

from __future__ import annotations

from .dropin import _DEFAULT_OPTIONS

_ENTRY_POINTS = ("simulate", "run", "run_build_step", "run_simulation_step", "run_setups")


def __getattr__(name):
    if name in _ENTRY_POINTS:
        from . import dropin

        return getattr(dropin, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def fast_simulate(
    *,
    kind="root",
    carrier_refine=_DEFAULT_OPTIONS["carrier_refine"],  # _engine.CARRIER_REFINE
    core_refine=_DEFAULT_OPTIONS["core_refine"],  # _engine.CORE_REFINE
    allow_unverified=False,
    engine="v1",
    **simulate_kwargs,
):
    """Same keyword inputs and outputs as ``simulate``: ``(carrier.T, signal.T, noise)``.

    Every array except ``optimized_parameters`` must be concrete (e.g. the dict returned
    by ``run_build_step``, closed over by the function you jit), because the sparse plans
    are built from the index arrays at trace time.  ``optimized_parameters`` may be traced
    and differentiated.

    kind: "root" (sparse LU with a dense pivoted root block, default) or "dense" (dense
    partially pivoted LU of the Schur system; slower, the fallback for weak topologies).
    carrier_refine: > 0 refines the carrier solve on a double-double residual until every
    component has settled; 0 is differometor's unrefined solve.
    core_refine: 2 (default) refines the signal and noise solves of the full system on a
    double-double residual until settled; 1 refines each Schur-core solve once in float64
    (about twice as fast on the JAX engine, ~1e-12 relative); 0 does not refine.
    allow_unverified: accepted for compatibility and ignored. Earlier versions accepted only
    one carrier row and 50 signal rows; every sweep shape is now covered by the parity tests
    (``tests/test_dropin.py``).
    """
    from . import _profile

    del allow_unverified
    if _profile.device() == "metal":
        from .dropin import simulate

        options = dict(kind=kind, carrier_refine=carrier_refine, core_refine=core_refine)
        if engine not in (None, "v1") or options != _DEFAULT_OPTIONS:
            raise ValueError("Metal requires the default root solver settings")
        return simulate(**simulate_kwargs)
    a = dict(simulate_kwargs)
    x = a.pop("optimized_parameters")
    if engine not in (None, "v1"):
        from . import _engine3 as E3

        return E3.simulate_arrays(a, x, E3.get_config(engine))
    from . import _engine as E

    return E.simulate_arrays(a, x, kind, carrier_refine, core_refine)
