"""``fast_simulate``: a drop-in for ``differometor.simulate.simulate``."""

from __future__ import annotations

import warnings

from . import _engine as E
from ._indexing import static

# The configuration the backend has been verified on (dfbench UIFOProblem, size 3):
# one carrier sweep row and 50 signal frequencies.
VERIFIED_CARRIER_ROWS = 1
VERIFIED_SIGNAL_ROWS = 50


def check_scope(arrays, allow_unverified=False):
    """Raise NotImplementedError for sweep shapes outside the verified configuration."""
    rc = static(arrays["carrier_changing_values"], "carrier_changing_values").shape
    rs = static(arrays["signal_changing_values"], "signal_changing_values").shape
    rows_c = rc[1] if len(rc) == 2 else 1
    rows_s = rs[1] if len(rs) == 2 else 1
    if rows_c == VERIFIED_CARRIER_ROWS and rows_s == VERIFIED_SIGNAL_ROWS:
        return
    msg = (f"differometor_fast is verified for {VERIFIED_CARRIER_ROWS} carrier sweep row and "
           f"{VERIFIED_SIGNAL_ROWS} signal sweep rows; got {rows_c} and {rows_s}")
    if not allow_unverified:
        raise NotImplementedError(msg + " (pass allow_unverified=True to run anyway, then check parity)")
    warnings.warn(msg, stacklevel=3)


def fast_simulate(*, kind="root", carrier_refine=E.CARRIER_REFINE, core_refine=E.CORE_REFINE,
                  allow_unverified=False, engine="v1", **simulate_kwargs):
    """Same keyword inputs and outputs as ``differometor.simulate.simulate``:
    ``(carrier.T, signal.T, noise)``.

    Every array except ``optimized_parameters`` must be concrete (e.g. the dict returned
    by ``run_build_step``, closed over by the function you jit), because the sparse plans
    are built from the index arrays at trace time.  ``optimized_parameters`` may be traced
    and differentiated.

    kind: "root" (sparse LU with a dense pivoted root block, default) or "dense" (dense
    partially pivoted LU of the Schur system; slower, the fallback for weak topologies).
    """
    a = dict(simulate_kwargs)
    x = a.pop("optimized_parameters")
    check_scope(a, allow_unverified)
    if engine not in (None, "v1"):
        from . import _engine3 as E3
        return E3.simulate_arrays(a, x, E3.get_config(engine))
    return E.simulate_arrays(a, x, kind, carrier_refine, core_refine)
