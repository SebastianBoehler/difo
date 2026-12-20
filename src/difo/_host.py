"""NumPy front end of the host engine: ``simulate`` and its pullback without tracing or compiling.

``_fused.Context`` solves one built setup from a complete parameter row. This module adds what
``differometor.simulate.simulate`` does before the solves, in NumPy: the optimized values are
written into the parameter row and the linking functions are applied; the pullback transposes
both steps. Nothing here imports JAX, and nothing is compiled: the first call costs the
``Context`` plans (tens of milliseconds), later calls only the solves.

The linking functions are differometor's scalar callables (``jnp.sqrt`` for a signal amplitude,
the identity, or a user's function). They are differentiated with a first-order dual number,
which covers holomorphic functions built from arithmetic and NumPy ufuncs. Any other function
is evaluated and transposed by JAX (imported at that point).
"""

from __future__ import annotations

import sys
from functools import partial

import numpy as np

from . import _entries, _fused, _profile
from ._lru import LRU, frozen

_FRONTS = LRU(16)


class Unsupported(Exception):
    """The host engine cannot plan these build arrays (the JAX engine can still solve them)."""


class _Dual:
    """Value and derivative of a holomorphic scalar function, elementwise on arrays."""

    __array_priority__ = 1000
    __slots__ = ("v", "d")

    def __init__(self, v, d):
        self.v, self.d = v, d

    @staticmethod
    def _parts(other):
        return (other.v, other.d) if isinstance(other, _Dual) else (other, 0.0)

    def __add__(self, other):
        v, d = self._parts(other)
        return _Dual(self.v + v, self.d + d)

    __radd__ = __add__

    def __neg__(self):
        return _Dual(-self.v, -self.d)

    def __pos__(self):
        return self

    def __sub__(self, other):
        v, d = self._parts(other)
        return _Dual(self.v - v, self.d - d)

    def __rsub__(self, other):
        return _Dual(other - self.v, -self.d)

    def __mul__(self, other):
        v, d = self._parts(other)
        return _Dual(self.v * v, self.d * v + self.v * d)

    __rmul__ = __mul__

    def __truediv__(self, other):
        v, d = self._parts(other)
        return _Dual(self.v / v, (self.d - self.v / v * d) / v)

    def __rtruediv__(self, other):
        return _Dual(other / self.v, -other * self.d / self.v**2)

    def __pow__(self, exponent):
        if isinstance(exponent, _Dual):
            value = self.v**exponent.v
            return _Dual(value, value * (exponent.d * np.log(self.v) + exponent.v * self.d / self.v))
        if np.ndim(exponent) == 0 and exponent == 0:
            return _Dual(self.v**exponent, 0.0 * self.d)  # d/dv v**0 = 0, also at v = 0
        return _Dual(self.v**exponent, exponent * self.v ** (exponent - 1) * self.d)

    def __rpow__(self, base):
        value = base**self.v
        return _Dual(value, value * np.log(base) * self.d)

    _UNARY = {
        np.sqrt: lambda v, y: 0.5 / y,
        np.exp: lambda v, y: y,
        np.log: lambda v, y: 1 / v,
        np.log10: lambda v, y: 1 / (v * np.log(10)),
        np.log2: lambda v, y: 1 / (v * np.log(2)),
        np.sin: lambda v, y: np.cos(v),
        np.cos: lambda v, y: -np.sin(v),
        np.tan: lambda v, y: 1 + y * y,
        np.sinh: lambda v, y: np.cosh(v),
        np.cosh: lambda v, y: np.sinh(v),
        np.tanh: lambda v, y: 1 - y * y,
        np.square: lambda v, y: 2 * v,
        np.reciprocal: lambda v, y: -y * y,
        np.negative: lambda v, y: -1.0,
        np.positive: lambda v, y: 1.0,
        np.deg2rad: lambda v, y: np.pi / 180,
        np.radians: lambda v, y: np.pi / 180,
        np.rad2deg: lambda v, y: 180 / np.pi,
        np.degrees: lambda v, y: 180 / np.pi,
    }
    _BINARY = {
        np.add: "__add__",
        np.subtract: "__sub__",
        np.multiply: "__mul__",
        np.divide: "__truediv__",
        np.power: "__pow__",
    }
    _REFLECTED = {np.add: "__radd__", np.subtract: "__rsub__", np.multiply: "__rmul__", np.divide: "__rtruediv__"}

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc in self._UNARY and len(inputs) == 1:
            if ufunc in (np.deg2rad, np.radians, np.rad2deg, np.degrees):  # real-only ufuncs
                value = self.v * self._UNARY[ufunc](self.v, None)
            else:
                value = ufunc(self.v)
            return _Dual(value, self._UNARY[ufunc](self.v, value) * self.d)
        if ufunc in self._BINARY and len(inputs) == 2:
            left, right = inputs
            if isinstance(left, _Dual):
                return getattr(left, self._BINARY[ufunc])(right)
            if ufunc is np.power:
                return right.__rpow__(left)
            return getattr(right, self._REFLECTED[ufunc])(left)
        return NotImplemented


def _numpy_function(function):
    """The NumPy namesake of a ``jax.numpy`` function (``jnp.sqrt`` -> ``np.sqrt``), else itself."""
    numpy = getattr(function, "__numpy__", None)
    if numpy is not None:
        return numpy
    jnp = sys.modules.get("jax.numpy")
    name = getattr(function, "__name__", None)
    if (
        jnp is not None
        and name
        and getattr(jnp, name, None) is function
        and isinstance(getattr(np, name, None), np.ufunc)
    ):
        return getattr(np, name)
    return function


class _Link:
    """One linking function on the values of the parameters it reads: value and transpose."""

    def __init__(self, function, positions):
        self.function, self.positions = function, positions
        self.host = _numpy_function(function)

    def evaluate(self, values):
        """(outputs, state) for ``values`` (complex, one per linked parameter)."""
        if self.host is not None:
            try:
                with np.errstate(all="ignore"):
                    out = self.host(_Dual(values, np.ones_like(values)))
                value, slope = (out.v, out.d) if isinstance(out, _Dual) else (out, 0.0)
                value = np.broadcast_to(np.asarray(value, np.complex128), values.shape)
                return value, np.broadcast_to(np.asarray(slope, np.complex128), values.shape)
            except Exception:  # noqa: BLE001  (not arithmetic and NumPy ufuncs: JAX below)
                self.host = None
        from ._lazy import jax

        def evaluate(inputs):
            return jax.vmap(self.function)(inputs.ravel()).reshape(inputs.shape)

        out, pullback = jax.vjp(evaluate, jax.numpy.asarray(values))
        return np.asarray(out, np.complex128), pullback

    @staticmethod
    def transpose(state, cotangent):
        if isinstance(state, np.ndarray):
            return cotangent * state
        import jax

        return np.asarray(state(jax.numpy.asarray(cotangent))[0])


def parameter_count(optimized_value_indices):
    """The length of ``optimized_parameters`` for these ``optimized_value_indices``."""
    return int(optimized_value_indices.max()) + 1 if optimized_value_indices.size else 0


def check_parameters(x, size):
    """Raise ValueError unless the last axis of ``x`` holds ``size`` values."""
    shape = np.shape(x)
    if not shape or shape[-1] != size:
        raise ValueError(f"optimized_parameters has shape {shape}; this build takes {size} values on its last axis")


class Front:
    """Parameter insertion and linking for one set of build arrays, with their transposes."""

    def __init__(self, a):
        from .build import _IDENTITY_LINK, LINKING_FUNCTIONS

        with _entries.host_analysis():  # plans without a JAX trace
            self.context = _fused.Context(a)
        self.complex_sweep = self.context.complex_sweep
        self.base = np.asarray(a["parameters"]).astype(np.complex128)[0]
        self.opi = np.asarray(a["optimized_parameter_indices"]).ravel()
        self.ovi = np.asarray(a["optimized_value_indices"]).ravel()
        self.size = parameter_count(self.ovi)
        self.li = np.asarray(a["linked_indices"]).ravel()
        self.itl = np.asarray(a["indices_to_link"]).ravel()
        indices = np.asarray(a["linking_function_indices"]).ravel()
        # ``lax.switch`` clamps the function index.
        indices = np.clip(indices, 0, max(len(LINKING_FUNCTIONS) - 1, 0))
        if indices.size == 1 and LINKING_FUNCTIONS[indices[0]] is _IDENTITY_LINK and np.array_equal(self.li, self.itl):
            self.li = self.li[:0]
            indices = indices[:0]
        self.links = tuple(_Link(LINKING_FUNCTIONS[g], np.flatnonzero(indices == g)) for g in np.unique(indices))

    def row(self, x):
        """The complete parameter row for optimized values ``x``, and the linking state."""
        x = np.asarray(x)
        check_parameters(x, self.size)
        row = self.base.copy() if x.ndim == 1 else np.broadcast_to(self.base, x.shape[:-1] + self.base.shape).copy()
        row[..., self.opi] = x[..., self.ovi]
        states = []
        if self.li.size:
            inputs = row[..., self.li]
            outputs = np.empty_like(inputs)
            for link in self.links:
                outputs[..., link.positions], state = link.evaluate(inputs[..., link.positions])
                states.append(state)
            row[..., self.itl] = outputs
        return row, states

    def transpose(self, x, states, row_bar):
        """Cotangent of ``x`` from the cotangent of the parameter row."""
        row_bar = np.array(row_bar, np.complex128)
        if self.li.size:
            out_bar = row_bar[..., self.itl]
            row_bar[..., self.itl] = 0
            in_bar = np.empty_like(out_bar)
            for link, state in zip(self.links, states):
                in_bar[..., link.positions] = link.transpose(state, out_bar[..., link.positions])
            np.add.at(row_bar, (..., self.li), in_bar)
        x = np.asarray(x)
        x_bar = np.zeros(x.shape, np.complex128)
        np.add.at(x_bar, (..., self.ovi), row_bar[..., self.opi])
        # The cotangent has the type of ``x`` (the real part for a real ``x``), as in JAX.
        return (x_bar if np.iscomplexobj(x) else x_bar.real).astype(x.dtype)


def _key(arrays):
    # By name: ``run_build_step`` returns the arrays in sorted or in signature order.
    return _profile.device() == "metal", tuple(id(arrays[name]) for name in sorted(arrays))


def applicable(arrays, *, native_only=False, key=None) -> bool:
    """Whether the host engine solves these build arrays (see ``_fused.applicable``)."""
    hit = _FRONTS.get(_key(arrays) if key is None else key)
    if hit is not None:
        return hit[0] is not None and (not native_only or hit[0].context._native is not None)
    return _fused.applicable(arrays, native_only=native_only)


def front(arrays, *, key=None) -> Front:
    """The plans of these build arrays, cached by the identity of the array objects.

    Raises ``Unsupported`` when the plans cannot be made, for example for a component
    function that the host backends cannot evaluate; the failure is cached as well."""
    if key is None:
        key = _key(arrays)
    hit = _FRONTS.get(key)
    if hit is None:
        try:
            made = Front(arrays)
        except Exception as exc:  # noqa: BLE001
            if _profile.device() == "metal":
                raise
            made = None
            failure = Unsupported(f"{type(exc).__name__}: {exc}")
            failure.__cause__ = exc
        hit = _FRONTS[key] = (made, frozen(arrays.values()))  # keep the ids alive
        if made is None:
            raise failure
    if hit[0] is None:
        raise Unsupported("the host engine could not plan these build arrays")
    return hit[0]


def clear():
    """Drop the cached plans."""
    _FRONTS.clear()


def _outputs(result):
    carrier, signal, noise = result
    return carrier, signal, np.squeeze(noise)


def _forward(context, row, real, *, retain=False):
    """``(outputs, row as passed)``. A row without imaginary parts is passed as float64 when
    ``real``: the engines then evaluate the real component formulas in real arithmetic
    (square roots, projections, sines) instead of complex. A formula that leaves the reals
    (the projection of a totally reflected beam, the root of a reflectivity above one) gives
    NaN or a singular system there, and the complex row runs."""
    solve = context.forward
    if context._native is not None:
        solve = partial(context._native.forward, retain=retain, bounded=True)
    if _profile.device() == "metal":
        return solve(row), row
    return _solve_row(solve, row, real)


def _solve_row(solve, row, real):
    if real and not row.imag.any():
        real_row = np.ascontiguousarray(row.real)
        try:
            with np.errstate(all="ignore"):
                outputs = solve(real_row)
        except Exception:  # noqa: BLE001  (the complex row decides)
            outputs = None
        if outputs is not None and not any(np.isnan(value).any() for value in outputs):
            return outputs, real_row
    return solve(row), row


def simulate(x, arrays, plan=None):
    """``(carrier.T, signal.T, noise)`` as NumPy arrays for optimized values ``x``.

    ``arrays`` is the dict of ``run_build_step`` without ``optimized_parameters``. The same
    dict (the same array objects) reuses its plans on later calls."""
    f = plan if plan is not None else front(arrays)
    row, _ = f.row(x)
    return _outputs(_forward(f.context, row, not f.complex_sweep)[0])


def simulate_with_pullback(x, arrays):
    """``(outputs, pullback)``: ``pullback((carrier_bar, signal_bar, noise_bar))`` returns the
    cotangent of ``x`` (JAX's convention for complex values), shaped and typed like ``x``."""
    f = front(arrays)
    x = np.array(x)
    row, states = f.row(x)
    ctx = f.context
    # A real ``x`` only reads the real part of the row's cotangent.
    (carrier, signal, noise), row = _forward(ctx, row, (not np.iscomplexobj(x)) and (not f.complex_sweep), retain=True)

    def pullback(cotangents):
        carrier_bar, signal_bar, noise_bar = cotangents
        backward = ctx.backward if ctx._native is None else partial(ctx._native.backward, bounded=True)
        row_bar = backward(
            row,
            np.asarray(carrier_bar).reshape(carrier.shape),
            np.asarray(signal_bar).reshape(signal.shape),
            np.asarray(noise_bar).reshape(noise.shape),
        )
        return f.transpose(x, states, row_bar)

    return _outputs((carrier, signal, noise)), pullback
