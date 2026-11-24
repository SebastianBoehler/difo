"""Concrete NumPy API for optical optimization."""

from functools import partial
from operator import index

import numpy as np

from . import _host
from .losses import MeanLogSensitivity


def _batch_forward(x, arrays, retain):
    front = _host.front(arrays)
    if front.context._native is None:
        raise RuntimeError("Batched simulation requires the difo native kernel")
    row, states = front.row(x)
    outputs, row = _host._forward(front.context, row, not np.iscomplexobj(x), retain=retain)
    return outputs, front, row, states


def _batch_outputs(outputs):
    carrier, signal, noise = outputs
    # Squeeze only the optical axes, preserving length-one batch dimensions.
    axes = tuple(axis for axis in (-2, -1) if noise.shape[axis] == 1)
    return carrier, signal, noise.squeeze(axis=axes)


def simulate_batch(x, arrays):
    """Simulate concrete designs shaped ``(..., parameters)`` with at least one batch axis.

    Each output has the batch dimensions followed by the shape of that output from
    ``simulate``. Pass the same build arrays for all designs. Requires the native kernel.
    """
    x = np.asarray(x)
    if x.ndim < 2:
        raise ValueError("simulate_batch expects at least one batch dimension and a parameter axis")
    outputs, *_ = _batch_forward(x, arrays, retain=False)
    return _batch_outputs(outputs)


def vjp(x, arrays):
    """Return the optical outputs and a pullback for concrete designs.

    The pullback accepts a tuple of three output cotangents with the output shapes
    and returns their vector–Jacobian product with respect to the designs.
    Complex cotangents pair with the output differential as ``Re(sum(ct * delta))``.
    """
    x = np.asarray(x)
    if x.ndim == 0 or x.dtype.kind not in "fc":
        raise ValueError("vjp expects floating-point or complex parameters")
    if x.ndim == 1:
        outputs, pullback = _host.simulate_with_pullback(x, arrays)
    else:
        native_outputs, front, row, states = _batch_forward(x, arrays, retain=True)
        outputs = _batch_outputs(native_outputs)

        def pullback(cotangents):
            return front.transpose(x, states, front.context._native.backward(row, *cotangents, bounded=True))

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
    if type(loss) is MeanLogSensitivity and x.ndim and x.dtype.kind in "fc":
        result = _sensitivity(loss, x, arrays)
        if result is not None:
            return result
    outputs, pullback = vjp(x, arrays)
    value, cotangents = loss(*outputs)
    value = np.asarray(value)
    if value.shape != x.shape[:-1] or value.dtype.kind not in "fiu":
        raise ValueError("The loss must return one real value per design")
    return value, pullback(cotangents)


def _sensitivity(loss, x, arrays):
    front = _host.front(arrays)
    native = front.context._native
    if native is None or isinstance(loss.noise_detector, (bool, np.bool_)):
        return None
    try:
        detector = index(loss.noise_detector)
        ports = tuple(map(index, loss.ports))
    except TypeError:
        return None
    if not (
        1 <= len(ports) <= 2 and all(-native.nc <= i < native.nc for i in ports) and -native.D <= detector < native.D
    ):
        return None
    first = ports[0] % native.nc
    second = ports[1] % native.nc if len(ports) == 2 else -1
    row, states = front.row(x)
    solve = partial(native.sensitivity, first=first, second=second, detector=detector % native.D)
    (value, gradient), _ = _host._solve_row(solve, row, not np.iscomplexobj(x))
    return value, front.transpose(x, states, gradient)
