"""NumPy column operators and their analytic transposes for the cold experiment."""

import numpy as np

e = np.e
log10 = np.log10
pi = np.pi


class Column:
    """One complex column on a local reverse-mode tape.

    For JAX's complex cotangent convention, the transpose of multiplication by
    a complex scalar multiplies by that same scalar. Conjugation transposes to
    conjugation. Every operand on the tape has the same column shape.
    """

    __array_priority__ = 1000

    def __init__(self, value, tape, *edges):
        self.value = value
        self.edges = edges
        self.cotangent = None
        tape.append(self)
        self.tape = tape

    def add_cotangent(self, contribution):
        self.cotangent = contribution if self.cotangent is None else self.cotangent + contribution

    def __add__(self, other):
        if isinstance(other, Column):
            return Column(self.value + other.value, self.tape, (self, _identity), (other, _identity))
        return Column(self.value + other, self.tape, (self, _identity))

    __radd__ = __add__

    def __neg__(self):
        return Column(-self.value, self.tape, (self, np.negative))

    def __sub__(self, other):
        if isinstance(other, Column):
            return Column(self.value - other.value, self.tape, (self, _identity), (other, np.negative))
        return Column(self.value - other, self.tape, (self, _identity))

    def __rsub__(self, other):
        return Column(other - self.value, self.tape, (self, np.negative))

    def __mul__(self, other):
        if isinstance(other, Column):
            return Column(
                self.value * other.value,
                self.tape,
                (self, lambda ct: ct * other.value),
                (other, lambda ct: ct * self.value),
            )
        return Column(self.value * other, self.tape, (self, lambda ct: ct * other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Column):
            return Column(
                self.value / other.value,
                self.tape,
                (self, lambda ct: ct / other.value),
                (other, lambda ct: -(ct * (self.value * (other.value**-2)))),
            )
        return Column(self.value / other, self.tape, (self, lambda ct: ct / other))

    def __rtruediv__(self, other):
        return Column(
            other / self.value,
            self.tape,
            (self, lambda ct: -(ct * (other * (self.value**-2)))),
        )

    def __pow__(self, exponent):
        return Column(
            self.value**exponent,
            self.tape,
            (self, lambda ct: ct * (exponent * self.value ** (exponent - 1))),
        )


def _identity(x):
    return x


def _unary(x, operation, transpose):
    if not isinstance(x, Column):
        return operation(x)
    value = operation(x.value)
    return Column(value, x.tape, (x, lambda ct: transpose(ct, x.value, value)))


def cos(x):
    return _unary(x, np.cos, lambda ct, x, _: ct * -np.sin(x))


def sin(x):
    return _unary(x, np.sin, lambda ct, x, _: ct * np.cos(x))


def cosh(x):
    return _unary(x, np.cosh, lambda ct, x, _: ct * np.sinh(x))


def sinh(x):
    return _unary(x, np.sinh, lambda ct, x, _: ct * np.cosh(x))


def exp(x):
    return _unary(x, np.exp, lambda ct, _, y: ct * y)


def sqrt(x):
    return _unary(x, np.sqrt, lambda ct, _, y: ct * (0.5 / y))


def radians(x):
    # np.radians does not accept complex operands.
    return x * (pi / 180)


def conj(x):
    return _unary(x, np.conj, lambda ct, _x, _y: np.conj(ct))


conjugate = conj


def _projection(x):
    result = np.sqrt((1 - x) * (1 + x))
    if np.iscomplexobj(x):
        result = np.where((x.real > 1) & (x.imag == 0), np.conj(result), result)
    return result


def cos_asin(x):
    # The cold JVP uses the asin derivative at the real-axis branch cut.
    return _unary(x, _projection, lambda ct, x, _: ((-x) * ct) * (1 / np.sqrt(1 - x * x)))


def array(columns):
    # The lower-sideband functions build a short input array and only index it.
    return tuple(columns)


class OutputColumns(tuple):
    """Keep constant and differentiable outputs separate until the final gather."""

    def __neg__(self):
        return OutputColumns(-column for column in self)


def standardize_output(columns):
    return OutputColumns([*columns, *([0] * (4 - len(columns)))])


def transpose(tape, outputs, cotangents):
    for output, cotangent in zip(outputs, cotangents):
        if isinstance(output, Column):
            output.add_cotangent(cotangent)
    for node in reversed(tape):
        if node.cotangent is not None:
            for parent, pullback in node.edges:
                parent.add_cotangent(pullback(node.cotangent))
    tape.clear()
