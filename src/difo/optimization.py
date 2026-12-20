"""Concrete NumPy API for optical optimization."""

from functools import partial
from math import prod
from operator import index

import numpy as np

from . import _autotune, _fused, _host, _profile
from ._sparse_build import SparseBase
from .losses import MeanLogSensitivity, mean_log_noise


def _batch_outputs(outputs):
    carrier, signal, noise = outputs
    # Squeeze only the optical axes, preserving length-one batch dimensions.
    axes = tuple(axis for axis in (-2, -1) if noise.shape[axis] == 1)
    return carrier, signal, noise.squeeze(axis=axes)


class _Batch:
    def __init__(self, x, arrays, *, gradient=False, full_outputs=False, sensitivity=False):
        _host.check_parameters(x, _host.parameter_count(np.asarray(arrays["optimized_value_indices"])))
        self.shape = x.shape[:-1]
        self.count = prod(self.shape)
        self.x = x.reshape(self.count, x.shape[-1])
        self.arrays = arrays
        self.work = _autotune.Work.from_arrays(arrays)
        # The same test _fused.Context uses to plan on the native kernel, so they never disagree.
        native = _profile.profile() != "jax" and _fused._native_supported(arrays)
        self.device = _autotune.choose(self.work, self.count, native=native, gradient=gradient, sensitivity=sensitivity)
        self.native = native and self.device is None
        if not self.native and isinstance(arrays["carrier_matrix"], SparseBase):
            raise RuntimeError("sparse builds require the native CPU engine")
        self.backend = self.device
        self.size = _autotune.cpu_chunk(
            self.work, self.count, gradient=gradient, full_outputs=full_outputs or (sensitivity and not self.native)
        )
        if _profile.device() == "metal":
            # Keep each built-in loss and its adjoint in the same factor budget.
            limit = _host.front(arrays).context._native.limit
            if self.size > limit:
                chunks = (self.size + limit - 1) // limit
                self.size = (self.size + chunks - 1) // chunks
        if not self.native and self.backend is None:
            if _profile.profile() != "jax":
                raise RuntimeError("Batched simulation requires the difo native kernel or a JAX GPU backend")
            from ._lazy import jax

            self.backend = jax.local_devices(backend="cpu")[0]

    def _assemble(self, size, function):
        result = None
        for start in range(0, max(1, self.count), size):
            stop = min(self.count, start + size)
            part = function(slice(start, stop))
            if start == 0 and stop == self.count:
                return tuple(v.reshape(self.shape + v.shape[1:]) for v in part)
            if result is None:
                result = tuple(np.empty((self.count, *v.shape[1:]), dtype=v.dtype) for v in part)
            for dest, value in zip(result, part):
                dest[start:stop] = value
        return tuple(v.reshape(self.shape + v.shape[1:]) for v in result)

    def _record(self, size):
        _autotune.record(self.device, self.count, size, self.work, engine="native" if self.native else "jax")

    def jax(self, mode, *args):
        from ._accelerator import program

        call = program(self.backend, self.arrays, mode)
        inputs = (self.x, *args)
        if not self.count or self.device is None:
            size = min(self.count, self.size)
            compiled = call.compile(size, inputs)[0]
        else:
            size, compiled = call.chunk(inputs)

        def run(s):
            values = call.run(compiled, size, [v[s] for v in inputs])
            return (values,) if mode == "pullback" else values

        while True:
            try:
                output = self._assemble(max(1, size), run)
            except RuntimeError as error:
                smaller = call.shrink(error, size, inputs) if self.device is not None else None
                if smaller is None:
                    raise
                size, compiled = smaller
            else:
                break
        self._record(size)
        return output

    def _native_forward(self, x, retain):
        front = _host.front(self.arrays)
        row, states = front.row(x)
        outputs, row = _host._forward(
            front.context, row, (not np.iscomplexobj(x)) and (not front.complex_sweep), retain=retain
        )

        def pullback(cotangents):
            return front.transpose(x, states, front.context._native.backward(row, *cotangents, bounded=True))

        return _batch_outputs(outputs), pullback

    def forward(self):
        if not self.native:
            return self.jax("forward")
        result = self._assemble(self.size, lambda s: self._native_forward(self.x[s], False)[0])
        self._record(self.size)
        return result

    def vjp(self):
        chunks = {}

        def native_forward(s):
            value, chunks[s.start] = self._native_forward(self.x[s], self.size >= self.count)
            return value

        if self.native:
            outputs = self._assemble(self.size, native_forward)
            self._record(self.size)
        else:
            outputs = self.forward()

        def pullback(cotangents):
            flat = [v.reshape((self.count, *v.shape[len(self.shape) :])) for v in cotangents]
            if not self.native:
                flat = [v.astype(out.dtype, copy=False) for v, out in zip(flat, outputs)]
                return self.jax("pullback", *flat)[0]
            return self._assemble(self.size, lambda s: (chunks[s.start](tuple(v[s] for v in flat)),))[0]

        return outputs, pullback

    def loss_and_grad(self, loss):
        if not self.native:
            return self.jax("gradient")

        def gradient(s):
            outputs, pullback = self._native_forward(self.x[s], True)
            value, cotangents = loss(*outputs)
            return value, pullback(cotangents)

        return self._native_chunks(gradient)

    def sensitivity_and_grad(self, loss):
        if isinstance(loss.noise_detector, (bool, np.bool_)):
            return None
        nc = self.arrays["carrier_matrix"].shape[0]
        nd = self.arrays["noise_selection_vectors"].shape[0]
        try:
            detector = index(loss.noise_detector)
            ports = tuple(map(index, loss.ports))
        except TypeError:
            return None
        if not (1 <= len(ports) <= 2 and all(-nc <= i < nc for i in ports) and -nd <= detector < nd):
            return None
        ports = tuple(i % nc for i in ports)
        if not self.native:
            return self.jax((ports, detector % nd))
        front = _host.front(self.arrays)
        native = front.context._native
        first = ports[0]
        second = ports[1] if len(ports) == 2 else -1
        solve = partial(native.sensitivity, first=first, second=second, detector=detector % native.D)

        def gradient(s):
            x = self.x[s]
            row, states = front.row(x)
            (value, gradient), _ = _host._solve_row(solve, row, (not np.iscomplexobj(x)) and (not front.complex_sweep))
            return value, front.transpose(x, states, gradient)

        return self._native_chunks(gradient)

    def _native_chunks(self, function):
        result = self._assemble(self.size, function)
        self._record(self.size)
        return result


def simulate_batch(x, arrays):
    """Simulate concrete designs shaped ``(..., parameters)`` with at least one batch axis.

    Each NumPy output has the batch dimensions followed by the shape of the corresponding
    output from ``simulate``. Pass the same build arrays for all designs.
    """
    x = np.asarray(x)
    if x.ndim < 2:
        raise ValueError("simulate_batch expects at least one batch dimension and a parameter axis")
    return _Batch(x, arrays, full_outputs=True).forward()


def vjp(x, arrays):
    """Return the optical outputs and a pullback for concrete designs.

    The pullback accepts a tuple of three output cotangents with the output shapes
    and returns their vector–Jacobian product with respect to the designs.
    Complex cotangents pair with the output differential as ``Re(sum(ct * delta))``.
    """
    x = np.array(x)
    if x.ndim == 0 or x.dtype.kind not in "fc":
        raise ValueError("vjp expects floating-point or complex parameters")
    if x.ndim == 1 and _profile.eager_host():
        outputs, pullback = _host.simulate_with_pullback(x, arrays)
        engine = "native" if _fused._native_supported(arrays) else "numpy"
        _autotune.record(None, 1, 1, engine=engine)
    else:
        batch = _Batch(x, arrays, gradient=True, full_outputs=True)
        outputs, pullback = batch.vjp()
    return _checked_vjp(outputs, pullback)


def _checked_vjp(outputs, pullback):
    shapes = tuple(output.shape for output in outputs)

    def apply(cotangents):
        cotangents = tuple(np.asarray(ct) for ct in cotangents)
        if tuple(ct.shape for ct in cotangents) != shapes:
            raise ValueError("The cotangents must match the shapes of the three optical outputs")
        return pullback(cotangents)

    return outputs, apply


def value_and_grad(loss, x, arrays):
    """Evaluate a NumPy loss and differentiate through the optical simulation.

    ``loss(carrier, signal, noise)`` returns a real value and the three output
    cotangents expected by ``vjp``. For a batch, the loss acts on each design
    independently and returns one value per design.
    """
    x = np.asarray(x)
    if x.ndim == 0 or x.dtype.kind not in "fc":
        raise ValueError("vjp expects floating-point or complex parameters")
    metal = _profile.device() == "metal"
    if (x.ndim > 1 and loss is mean_log_noise) or (metal and type(loss) is MeanLogSensitivity):
        return _Batch(x, arrays, gradient=True).loss_and_grad(loss)
    optical = None
    if type(loss) is MeanLogSensitivity and (
        _fused._native_supported(arrays) or _profile.profile() == "jax" or _profile.gpu_device() is not None
    ):
        batch = _Batch(x, arrays, gradient=True, sensitivity=True)
        result = batch.sensitivity_and_grad(loss)
        if result is not None:
            return result
        if not batch.native:
            optical = _checked_vjp(*batch.vjp())
    outputs, pullback = vjp(x, arrays) if optical is None else optical
    value, cotangents = loss(*outputs)
    value = np.asarray(value)
    if value.shape != x.shape[:-1] or value.dtype.kind not in "fiu":
        raise ValueError("The loss must return one real value per design")
    return value, pullback(cotangents)
