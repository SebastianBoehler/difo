"""Full-field Metal implementation of the optical forward and adjoint interface."""

from math import prod
from threading import Lock

import numpy as np

from difo import _hardware

from .bridge import _Sweep


class Context:
    def __init__(self, arrays):
        self.sweep = _Sweep(arrays, True, None)
        plan = self.sweep.plan
        self.nc, self.ns, self.D = plan.nc, plan.ns, plan.nd
        self.carrier_rows = plan.nc_rows
        self.R = max(plan.nc_rows, plan.ns_rows)
        self.complex_sweep = bool(np.any(plan.ccv.imag) or np.any(plan.scv.imag))
        self.lock = Lock()
        self.retained = None
        # Bound solver storage separately from output arrays. Scale down for
        # larger optical systems, longer sweeps and additional noise detectors.
        work = self.R * (self.ns * (self.D + 1) + len(plan.spos))
        # Budget about 128 bytes per complex entry across the original
        # matrix, factors, residuals and tapes. Leave room for other plans.
        available = _hardware.available_ram()
        budget = 1 << 30 if available is None else min(1 << 30, available // 8)
        self.limit = min(32, max(1, budget // (128 * work)))

    def _rows(self, p):
        if not p.ndim or p.shape[-1] != self.sweep.plan.parameters or not np.isfinite(p).all():
            raise ValueError("Expected finite optical parameter rows")
        return p.reshape(prod(p.shape[:-1]), p.shape[-1])

    def forward(self, p0, *, retain=False, bounded=False):
        p = np.asarray(p0)
        rows = self._rows(p)
        with self.lock:
            self.retained = None
            if 0 < len(rows) <= self.limit:
                outputs = self.sweep.run(len(rows), rows, retain=retain)
                if retain:
                    self.retained = rows.copy()
            else:
                outputs = tuple(
                    np.empty((len(rows), *shape), dtype=dtype)
                    for shape, dtype in zip(self.sweep.shapes, (complex, complex, float), strict=True)
                )
                for start in range(0, len(rows), self.limit):
                    sel = slice(start, start + self.limit)
                    result = self.sweep.run(len(rows[sel]), rows[sel])
                    for dest, values in zip(outputs, result, strict=True):
                        dest[sel] = values
        if not all(np.isfinite(v).all() for v in outputs):
            raise FloatingPointError("Nonfinite Metal optical output")
        return tuple(v.reshape(p.shape[:-1] + v.shape[1:]) for v in outputs)

    def backward(self, p0, ct_c, ct_sig, ct_noise, *, bounded=False):
        p = np.asarray(p0)
        rows = self._rows(p)
        cts = [
            np.asarray(ct).reshape((len(rows), *shape))
            for ct, shape in zip((ct_c, ct_sig, ct_noise), self.sweep.shapes, strict=True)
        ]
        grad = np.empty(rows.shape, dtype=np.complex128)
        with self.lock:
            # Pullbacks can be interleaved or called repeatedly. Only reuse
            # factors when every parameter still matches the retained sweep.
            saved, self.retained = self.retained, None
            for start in range(0, len(rows), self.limit):
                sel = slice(start, start + self.limit)
                count = len(rows[sel])
                if saved is None or not np.array_equal(rows, saved):
                    self.sweep.run(count, rows[sel], retain=True)
                grad[sel] = self.sweep.run(count, cts=tuple(ct[sel] for ct in cts))
        if not np.isfinite(grad).all():
            raise FloatingPointError("Nonfinite Metal optical gradient")
        result = grad if np.iscomplexobj(p) else grad.real
        return np.ascontiguousarray(result.reshape(p.shape), dtype=p.dtype)
