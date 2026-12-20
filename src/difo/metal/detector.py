"""Preserve native readout arithmetic when sidebands nearly cancel."""

import jax
import numpy as np

from difo._fused_jax import simulate

# Allow for rounding in two complex products and the detector subtraction.
# Compare the estimated absolute forward error against the gradient tolerance.
_LIMIT = 8 * np.finfo(float).eps / 1e-9


def cancellation(results, sweeps, floor, frequencies):
    # The signal is the denominator of sensitivity_qamplfreq_noise. The
    # amplitude and frequency terms enter its numerator in quadrature. Each
    # therefore competes with at least the quantum noise, in matching units.
    quantum = np.abs(results[0][2])
    scales = (None, 4e-9, 1e-8 * frequencies)
    for (carrier, signal, _), sweep, scale in zip(results, sweeps, scales, strict=True):
        c = carrier[:, sweep.ports]
        k = len(sweep.ports)
        upper = np.conj(c) * signal[:, :k]
        lower = c * signal[:, k:]
        field = upper + lower
        transfer = field[:, 0] if k == 1 else field[:, 0] - field[:, 1]
        magnitude = (np.abs(upper) + np.abs(lower)).sum(axis=1)
        reference = np.maximum(np.abs(transfer), floor)
        if scale is not None:
            reference = np.maximum(reference, quantum / scale)
        if np.any(_LIMIT * magnitude > reference):
            return True
    return False


class _Readout:
    """Expose the retained Metal fields with the native JAX callback shapes."""

    def __init__(self, sweep):
        self.nc = sweep.plan.nc
        self.ns = sweep.plan.ns
        self.R = sweep.plan.ns_rows
        self.carrier_rows = self.D = 1
        self.ports = sweep.ports
        self.indices = np.r_[sweep.ports, sweep.ports + self.nc]
        # simulate() uses this hook for batched retained solves. The fields
        # and reverse action both belong to the current Metal invocation.
        self._native = self

    def forward(self, row, *, retain=False):
        if not np.array_equal(row, self.row):
            raise ValueError("Metal detector parameters changed after the forward solve")
        carrier, signal, noise = self.fields
        full = np.zeros((len(row), self.ns, self.R), np.complex128)
        full[:, self.indices] = signal
        return carrier, full, noise[:, None, :]

    def backward(self, row, carrier, signal, noise):
        if not np.array_equal(row, self.row):
            raise ValueError("Metal adjoint parameters changed after the forward solve")
        return self.reverse((np.asarray(carrier), np.asarray(signal)[:, self.indices], np.asarray(noise)[:, 0]))


class AlignedReadout:
    """Use the same JAX expression and tensor shapes as the fused CPU readout.

    Compacting detector ports changes multiply-add rounding in the compiled
    derivative. Keep the Metal solves and expand only at the readout boundary.
    The owning solver holds its lock until all three callbacks complete.
    """

    def __init__(self, arrays, sweeps, objective):
        self.contexts = tuple(_Readout(s) for s in sweeps)

        def evaluate(x):
            setups = [
                (*simulate(x, a, ctx, differentiable=False), ctx.ports)
                for a, ctx in zip(arrays, self.contexts, strict=True)
            ]
            return objective(setups[0][0], setups)

        self.score = jax.jit(jax.vmap(evaluate))
        self.differentiate = jax.jit(jax.vmap(jax.value_and_grad(evaluate, has_aux=True)))

    def __call__(self, x, grad, rows, forward, reverse):
        try:
            for i, (ctx, row, fields) in enumerate(zip(self.contexts, rows, forward, strict=True)):
                ctx.row, ctx.fields = row, fields
                ctx.reverse = lambda ct, index=i: reverse(index, ct)
            return jax.device_get(self.differentiate(x) if grad else self.score(x))
        finally:
            for ctx in self.contexts:
                ctx.row = ctx.fields = ctx.reverse = None
