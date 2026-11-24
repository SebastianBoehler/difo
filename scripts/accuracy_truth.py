"""Extended-precision truth of difo's model: every solve refined to the correctly rounded
solution of the stored float64 system.

``TruthContext(arrays)`` is the NumPy ``_fused.Context`` (same assembly: the same component
formulas, the same float64 matrices) with every solve replaced: a sparse LU (SciPy SuperLU,
partial pivoting) refined on a double-double residual with the solution carried as
``hi + lo`` until every component has settled, and the noise reductions summed exactly
(``math.fsum``). Forward and reverse pass (``backward``) both, so it gives truth gradients
of any loss through ``difo.value_and_grad``-style cotangents.

This converges to the exact solution of the float64 systems whenever ``cond(A) * eps < 1``.
``TruthContext.steps`` records the refinement steps of each solve and its last change (the
largest correction relative to the component it corrected). A solve whose corrections stopped
shrinking above a unit roundoff is listed in ``TruthContext.unconverged`` with that change:
the components it names are resolved only to that relative accuracy (they lie far below the
largest, at the limit of a double-double residual).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from difo import _compensated as K
from difo import _fused

CAP = 40


@contextmanager
def numpy_engine():
    """Build ``_fused.Context`` objects on the NumPy kernel even when the native one exists."""
    original = _fused._native_supported
    _fused._native_supported = lambda a: False
    try:
        yield
    finally:
        _fused._native_supported = original


def _solve_refined(matrix, rows, values, b, trans, log):
    """Solve one system to its correctly rounded solution. ``matrix``: CSC of the system;
    ``rows``: ``K.Rows`` of the pattern of the matrix actually solved (A, A^T or A^H)."""
    lu = spla.splu(matrix.tocsc(), permc_spec="COLAMD", diag_pivot_thresh=1.0)
    mode = {0: "N", 1: "T", 2: "H"}[trans]

    def solve(r):
        return lu.solve(np.ascontiguousarray(r), trans=mode)

    prepared = rows.prepare(values[None], conj=trans == 2)

    def residual(rhs, hi, lo):
        return rows.residual(prepared, rhs[None], hi[None], None if lo is None else lo[None])[0]

    changes = []
    x, steps = K.refine(solve, residual, b, CAP, tolerance=K.EPS, stall=np.inf, predict=False, report=changes)
    log.append((steps, changes[0]))
    return x


class _TruthLU:
    """Drop-in for ``_fused._SparseLU`` with truth solves."""

    def __init__(self, pattern, log):
        self.p, self.log = pattern, log
        self.rows = {0: K.Rows(pattern.rows, pattern.cols, pattern.n), 1: K.Rows(pattern.cols, pattern.rows, pattern.n)}

    def factor(self, vals):
        return (np.asarray(vals),)

    def solve(self, f, b, trans=0, refine=None):
        vals = f[0]
        b = np.asarray(b, np.complex128)
        out = np.empty(b.shape, np.complex128)
        for r in range(b.shape[0]):
            m = sp.csc_matrix((vals[r], (self.p.rows, self.p.cols)), shape=(self.p.n, self.p.n))
            out[r] = _solve_refined(m, self.rows[min(trans, 1)], vals[r], b[r], trans, self.log)
        return out


class TruthContext(_fused.Context):
    def __init__(self, arrays):
        with numpy_engine():
            super().__init__(arrays)
        self.steps = []
        self.lu = _TruthLU(self.S, self.steps)

    @property
    def unconverged(self):
        """Solves that ended above a unit roundoff: their last componentwise change."""
        return [c for _, c in self.steps if c > K.EPS]

    def _carrier_solve(self, A, b, trans=0):
        A = np.asarray(A, np.complex128)
        r, c = np.nonzero(A)
        m = sp.csc_matrix((A[r, c], (r, c)), shape=A.shape)
        rows = K.Rows(c, r, A.shape[0]) if trans else K.Rows(r, c, A.shape[0])
        return _solve_refined(m, rows, A[r, c], np.asarray(b, np.complex128), trans, self.steps)

    @staticmethod
    def _noise_sum(cov, s):
        # Re(cov conj(s)) = cov.re s.re + cov.im s.im, every product and the sum exact
        s = np.broadcast_to(s, cov.shape)
        p1, e1 = K.two_prod(cov.real, s.real)
        p2, e2 = K.two_prod(cov.imag, s.imag)
        terms = np.concatenate([p1, e1, p2, e2], axis=1)
        return np.array([math.fsum(row) for row in terms])


def truth_outputs(arrays, row):
    """``(carrier, signal, noise)`` of the truth for a complete parameter row."""
    return TruthContext(arrays).forward(row)
