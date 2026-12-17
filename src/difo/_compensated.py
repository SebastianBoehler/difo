"""Compensated (double-double) residuals and iterative refinement in NumPy.

``b - A x`` is accumulated with error-free transformations (Dekker's TwoProduct, Knuth's
TwoSum) and rounded once, so the residual of a computed solution is exact to about
``eps**2 * |A| |x|`` instead of ``eps * |A| |x|``. Refinement on that residual converges to
the solution of the stored float64 system whenever ``cond(A) * eps < 1``; refinement on a
float64 residual stops at ``cond(A) * eps``. The solution can be carried as an unevaluated
sum ``hi + lo`` so the result is rounded once, at the end.

``Rows`` is a static sparsity pattern in ELL layout (one column of products per position in
a row), so a batch of matrices sharing the pattern is handled by a few vectorized passes.
"""

from __future__ import annotations

import numpy as np

_SPLIT = 134217729.0  # 2**27 + 1
EPS = np.finfo(np.float64).eps / 2  # unit roundoff


def two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def _split(a):
    c = _SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, al * bl - (((p - ah * bh) - al * bh) - ah * bl)


class Rows:
    """Rows of a static pattern ``(rows, cols)`` of size ``n``.

    ``prepare(values)`` splits the matrix values of a batch (R, nz) once for Dekker's
    TwoProduct; ``residual(prepared, b, hi, lo)`` then returns ``b - A (hi + lo)`` for
    right-hand sides ``b`` and solutions ``hi + lo`` (R, n) in double-double: Ogita, Rump and
    Oishi's Dot2, every product split exactly into its rounded value and its error, the
    rounded values added by TwoSum, all errors added in plain arithmetic. The terms are
    visited in passes: pass ``k`` adds the ``k``-th term of every row that has one, so each
    pass is one vectorized TwoSum over the batch."""

    def __init__(self, rows, cols, n):
        rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
        self.n, self.rows, self.cols = n, rows, cols
        order = np.lexsort((cols, rows))
        self.slot, self.col, row = order, cols[order], rows[order]
        counts = np.bincount(row, minlength=n)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        position = np.arange(row.size) - np.repeat(start, counts)
        last = int(position.max(initial=-1))
        self.passes = [(row[position == k], np.flatnonzero(position == k)) for k in range(last + 1)]
        self.filled = np.flatnonzero(counts)  # rows with a term, and where their terms start
        self.starts = start[self.filled]

    def _rowsum(self, terms):
        out = np.zeros(terms.shape[:-1] + (self.n,), terms.dtype)
        if self.filled.size:
            out[..., self.filled] = np.add.reduceat(terms, self.starts, axis=-1)
        return out

    def prepare(self, values, conj=False):
        a = np.asarray(values)[..., self.slot]
        if conj:
            a = np.conj(a)
        return a, (a.real, *_split(a.real)), (a.imag, *_split(a.imag))

    def residual(self, prepared, b, hi, lo=None):
        a, (ar, arh, arl), (ai, aih, ail) = prepared
        x = hi[..., self.col]
        xr, xrh, xrl = x.real, *_split(x.real)
        xi, xih, xil = x.imag, *_split(x.imag)

        def product(u, uh, ul, v, vh, vl):
            p = u * v
            return p, ul * vl - (((p - uh * vh) - ul * vh) - uh * vl)

        p1, e1 = product(ar, arh, arl, xr, xrh, xrl)
        p2, e2 = product(ai, aih, ail, xi, xih, xil)
        p3, e3 = product(ar, arh, arl, xi, xih, xil)
        p4, e4 = product(ai, aih, ail, xr, xrh, xrl)
        # a x = (p1 - p2) + i (p3 + p4) exactly with the errors e; each pair is added by
        # TwoSum, then subtracted from b term by term
        real, fr = two_sum(p2, -p1)
        imag, fi = two_sum(-p3, -p4)
        low_r, low_i = fr + (e2 - e1), fi - (e3 + e4)
        if lo is not None:
            ax = a * lo[..., self.col]
            low_r, low_i = low_r - ax.real, low_i - ax.imag
        sr, si = np.array(np.real(b), np.float64), np.array(np.imag(b), np.float64)
        cr, ci = self._rowsum(low_r), self._rowsum(low_i)
        for target, terms in self.passes:
            sr[..., target], f = two_sum(sr[..., target], real[..., terms])
            cr[..., target] += f
            si[..., target], f = two_sum(si[..., target], imag[..., terms])
            ci[..., target] += f
        return (sr + cr) + 1j * (si + ci)


def dd_add(hi, lo, d):
    """``(hi + lo) + d`` as a new unevaluated sum."""
    sr, er = two_sum(hi.real, d.real)
    si, ei = two_sum(hi.imag, d.imag)
    er = er + lo.real
    ei = ei + lo.imag
    hr, lr = two_sum(sr, er)
    hi_, li = two_sum(si, ei)
    return hr + 1j * hi_, lr + 1j * li


FLOOR = 2.0**-100  # normwise limit of a double-double residual (a few eps**2)
STALLED = 2.0**-10  # larger changes still resolve small components: not a stall


def refine(solve, residual, b, iterations, *, tolerance=EPS, stall=0.5, predict=True, report=None):
    """Iterative refinement of ``solve(b)`` on a compensated ``residual(b, hi, lo)``, with
    the solution carried as the unevaluated sum ``hi + lo``.

    The change of a step is the largest correction relative to the component it corrects,
    over the components above ``FLOOR`` times the largest. Refinement stops once a change is
    below ``tolerance`` (every component settled), or (``predict``) once the next change,
    predicted from the rate of convergence, is: ``change**2 / previous`` with the first
    solve counted as a change of one (a first correction of 1e-9 predicts 1e-18). It also
    stops when a change is more than ``stall`` times the previous one (no further progress:
    the system is too ill-conditioned for the factors), and after ``iterations``
    corrections. Returns ``(x, steps)``; ``report`` (a list) receives the last change. The native kernel runs the same algorithm
    (``SparseLU::solve``)."""
    hi = solve(b)
    lo = np.zeros_like(hi)
    previous, steps = 1.0, 0
    for steps in range(1, iterations + 1):  # noqa: B007
        d = solve(residual(b, hi, lo if steps > 1 else None))
        size = np.abs(hi)
        smallest = FLOOR * np.max(size, axis=-1, keepdims=True)
        moved = np.abs(d)
        ratio = np.divide(moved, np.maximum(size, smallest), out=np.zeros_like(moved), where=moved > smallest)
        change = float(ratio.max()) if ratio.size else 0.0
        hi, lo = dd_add(hi, lo, d)
        if change <= tolerance or (predict and change * change <= tolerance * previous):
            break
        if steps > 1 and STALLED >= change > stall * previous:
            break
        previous = change
    if report is not None:
        report.append(change)
    return hi + lo, steps


def complex_dot(*terms):
    """``sum(sign * a * b)`` over ``(sign, a, b)`` (complex arrays, ``sign`` = +1 or -1), with
    every product and sum carried in double-double and rounded once: a balanced readout's
    difference of two nearly equal demodulated signals loses no digits to the subtraction."""
    real, imag = [], []
    for sign, a, b in terms:
        ar, ai, br, bi = np.real(a), np.imag(a), np.real(b), np.imag(b)
        real += [two_prod(sign * ar, br), two_prod(-sign * ai, bi)]
        imag += [two_prod(sign * ar, bi), two_prod(sign * ai, br)]

    def total(parts):
        s, c = parts[0][0], parts[0][1]
        for p, e in parts[1:]:
            s, f = two_sum(s, p)
            c = c + (f + e)
        return s + c

    return total(real) + 1j * total(imag)
