"""``fast_simulate``: a drop-in for ``differometor.simulate.simulate`` with engine options."""

from __future__ import annotations

from . import _engine as E


def fast_simulate(
    *,
    kind="root",
    carrier_refine=E.CARRIER_REFINE,
    core_refine=E.CORE_REFINE,
    allow_unverified=False,
    engine="v1",
    **simulate_kwargs,
):
    """Same keyword inputs and outputs as ``differometor.simulate.simulate``:
    ``(carrier.T, signal.T, noise)``.

    Every array except ``optimized_parameters`` must be concrete (e.g. the dict returned
    by ``run_build_step``, closed over by the function you jit), because the sparse plans
    are built from the index arrays at trace time.  ``optimized_parameters`` may be traced
    and differentiated.

    kind: "root" (sparse LU with a dense pivoted root block, default) or "dense" (dense
    partially pivoted LU of the Schur system; slower, the fallback for weak topologies).
    allow_unverified: accepted for compatibility and ignored. Earlier versions accepted only
    one carrier row and 50 signal rows; every sweep shape is now covered by the parity tests
    (``tests/test_dropin.py``).
    """
    del allow_unverified
    a = dict(simulate_kwargs)
    x = a.pop("optimized_parameters")
    if engine not in (None, "v1"):
        from . import _engine3 as E3

        return E3.simulate_arrays(a, x, E3.get_config(engine))
    return E.simulate_arrays(a, x, kind, carrier_refine, core_refine)
