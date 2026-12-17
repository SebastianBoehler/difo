"""Trace the existing component formulas into the native entry evaluator's instruction set."""

import functools
import sys

import numpy as np

from . import _components
from ._entries import _UPSTREAM, _copy_column_function
from ._numpy_components import array, e, log10, pi, standardize_output  # noqa: F401

# Match Op in _native_src/abi.h.
_INPUT, _LITERAL, _ADD, _SUB, _MUL, _DIV, _NEG, _SQUARE = range(8)
_COS, _SIN, _EXP, _SQRT, _CONJ, _PROJECTION, _COSH, _SINH = range(8, 16)


class _Value:
    __array_priority__ = 1000

    def __init__(self, program, index):
        self.program = program
        self.index = index

    def _op(self, op, other=None, reverse=False):
        left, right = self.index, -1
        if other is not None:
            right = _constant(self.program, other)
        if reverse:
            left, right = right, left
        index = len(self.program)
        self.program.append((op, left, right, False, 0))
        return _Value(self.program, index)

    def __add__(self, other):
        return self._op(_ADD, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._op(_SUB, other)

    def __rsub__(self, other):
        return self._op(_SUB, other, reverse=True)

    def __mul__(self, other):
        return self._op(_MUL, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._op(_DIV, other)

    def __rtruediv__(self, other):
        return self._op(_DIV, other, reverse=True)

    def __neg__(self):
        return self._op(_NEG)

    def __pow__(self, exponent):
        if exponent != 2:
            raise ValueError(f"Unsupported native component exponent {exponent}")
        return self._op(_SQUARE)


def _constant(program, value):
    if isinstance(value, _Value):
        return value.index
    program.append((_LITERAL, -1, -1, np.iscomplexobj(value), complex(value)))
    return len(program) - 1


def _unary(op, fallback):
    def apply(x):
        return x._op(op) if isinstance(x, _Value) else fallback(x)

    return apply


cos = _unary(_COS, np.cos)
sin = _unary(_SIN, np.sin)
exp = _unary(_EXP, np.exp)
sqrt = _unary(_SQRT, np.sqrt)
conj = conjugate = _unary(_CONJ, np.conj)
cosh = _unary(_COSH, np.cosh)
sinh = _unary(_SINH, np.sinh)
cos_asin = _unary(_PROJECTION, lambda x: np.sqrt((1 - x) * (1 + x)))


def radians(x):
    return x * (pi / 180)


_INSTRUCTIONS = np.dtype(
    [("op", np.int32), ("left", np.int32), ("right", np.int32), ("complex", np.int32), ("value", np.complex128)]
)


@functools.cache
def compile_program(index, width, swept=()):
    program = [(_INPUT, i, -1, False, 0) for i in range(width)]
    args = tuple(_Value(program, i) for i in range(width))
    backend = sys.modules[__name__]
    function = _copy_column_function(
        _components.COLD_FUNCTIONS[index],
        {
            _UPSTREAM: {"jnp": backend, "standardize_output": standardize_output},
            _components.__name__: {"jnp": backend, "_cos_asin": cos_asin},
        },
    )
    outputs = tuple(_constant(program, v) for v in function(args))
    used = set(outputs)
    for i in range(len(program) - 1, width - 1, -1):
        if i in used:
            used.update(v for v in program[i][1:3] if v >= 0)
    # Intern identical expressions without reordering operands or conflating signed zeros.
    # Merging active paths changes the order of cotangent summation near
    # cancellation. Only literal and sweep-only expressions have no adjoint.
    code, slots, remap = [], {}, {}
    fixed = set(swept)
    for i, (op, left, right, cx, value) in enumerate(program):
        if i not in used:
            continue
        if op != _INPUT:
            if (left < 0 or left in fixed) and (right < 0 or right in fixed):
                fixed.add(i)
            left, right = remap.get(left, -1), remap.get(right, -1)
        key = (op, left, right, cx, np.complex128(value).tobytes()) if i in fixed else i
        if key not in slots:
            slots[key] = len(code)
            code.append((op, left, right, cx, value))
        remap[i] = slots[key]
    return (
        np.array(code, dtype=_INSTRUCTIONS),
        tuple(remap[i] for i in outputs),
        tuple(i for i in range(width) if i in used),
    )
