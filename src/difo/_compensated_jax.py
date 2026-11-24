"""Compensated residuals and adaptive iterative refinement for the JAX engine.

The JAX counterpart of ``_compensated`` (NumPy) and of the native kernel's
``SparseLU::solve``: ``b - A x`` in double-double for a sparse pattern, and a refined solver
for ``lax.custom_linear_solve`` that carries the solution as ``hi + lo`` and stops once every
component has settled (or the next correction, predicted from the rate of convergence, would
not change it), with the same thresholds.

The sums are order independent, so XLA may fuse and reorder them freely: every product is
written as four exact partial products of its operands' 26-bit halves (Dekker's splitting),
and the terms of a row are summed exactly by error-free extraction (Rump, Ogita and Oishi):
with ``sigma`` a power of two well above the row's terms, ``q = (sigma + t) - sigma`` puts
``t`` on a common grid, so the ``q`` of a row add up without rounding in any order (a segment
sum is fine), and ``t - q`` is exact. Only the small remainders are summed in plain
arithmetic. (Dekker's TwoProduct error formula, used by the NumPy and C++ versions, does not
survive XLA:CPU's multiply-add contraction under ``jit``.)
"""

from __future__ import annotations

import numpy as np

from ._compensated import EPS, FLOOR, STALLED
from ._lazy import jnp, lax

_SPLIT = 134217729.0  # 2**27 + 1
MAX_STEPS = 10


def _split(a):
    """``a = hi + lo`` exactly, each half with at most 26 significant bits, so every product
    of two halves is exact. The barrier keeps ``c - a`` from being contracted into an FMA
    with the product that makes ``c`` (XLA:CPU contracts multiply-adds)."""
    c = lax.optimization_barrier(_SPLIT * a)
    hi = c - (c - a)
    return hi, a - hi


def _partials(a, b):
    """The four exact partial products whose sum is ``a * b`` (Dekker's splitting). Kept as
    separate terms, they need no error formula, so no compiler rewrite of one can spoil it."""
    ah, al = _split(a)
    bh, bl = _split(b)
    return [ah * bh, ah * bl, al * bh, al * bl]


class Pattern:
    """A static sparsity pattern ``(rows, cols)`` of an ``n``-by-``n`` matrix."""

    def __init__(self, rows, cols, n):
        self.rows, self.cols, self.n = np.asarray(rows, np.int32), np.asarray(cols, np.int32), int(n)
        counts = np.bincount(self.rows, minlength=self.n)
        # ELL layout: row i's terms at ell[i, :counts[i]], padded with nz (a zero term), so
        # the row sums and maxima are dense reductions (XLA:CPU scatters are slow)
        order = np.argsort(self.rows, kind="stable")
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        position = np.arange(order.size) - np.repeat(start, counts)
        self.ell = np.full((self.n, max(int(counts.max(initial=0)), 1)), order.size, np.int32)
        self.ell[self.rows[order], position] = order
        # sigma = 2^ceil(log2(largest term * scale)): 8 exact partial products per entry, b,
        # and a margin of 4
        self.scale = jnp.asarray(4.0 * (8 * counts + 2))

    def transposed(self):
        return Pattern(self.cols, self.rows, self.n)

    def _rows(self, terms):
        """(..., nz, k) -> (..., n, width, k), padded with zeros."""
        pad = jnp.zeros(terms.shape[:-2] + (1, terms.shape[-1]), terms.dtype)
        return jnp.concatenate([terms, pad], axis=-2)[..., self.ell, :]

    def _exact(self, b, terms, low):
        """``b + sum(terms) + sum(low)`` per row (terms (nz, k)), rounded once."""
        big = jnp.maximum(jnp.abs(b), jnp.max(self._rows(jnp.abs(terms)), axis=(0, 2)))
        _, exponent = jnp.frexp(big * self.scale[:, None])
        sigma = jnp.ldexp(jnp.ones_like(big), exponent)
        s = sigma[self.rows]
        q = (s[None] + terms) - s[None]
        qb = (sigma + b) - sigma
        exact = qb + jnp.sum(self._rows(q), axis=(0, 2))
        rest = (b - qb) + jnp.sum(self._rows(jnp.sum(terms - q, axis=0) + low), axis=1)
        return exact + rest

    def residual(self, values, b, hi, lo=None, conj=False):
        """``b - A (hi + lo)`` with ``A`` the matrix of ``values`` on the pattern; ``b``, ``hi``,
        ``lo`` of shape (n,) or (n, k)."""
        vector = b.ndim == 1
        if vector:
            b, hi = b[:, None], hi[:, None]
            lo = None if lo is None else lo[:, None]
        a = jnp.conj(values) if conj else values
        ar, ai = jnp.real(a)[:, None], jnp.imag(a)[:, None]
        x = hi[self.cols]
        xr, xi = jnp.real(x), jnp.imag(x)
        # b - a x: Re = b.re - ar xr + ai xi, Im = b.im - ar xi - ai xr, every product as
        # its exact partial products
        real_terms = [-t for t in _partials(ar, xr)] + _partials(ai, xi)
        imag_terms = [-t for t in _partials(ar, xi)] + [-t for t in _partials(ai, xr)]
        low_r = low_i = jnp.zeros_like(xr)
        if lo is not None:
            ax = a[:, None] * lo[self.cols]
            low_r, low_i = -jnp.real(ax), -jnp.imag(ax)
        real = self._exact(jnp.real(b), jnp.stack(real_terms), low_r)
        imag = self._exact(jnp.imag(b), jnp.stack(imag_terms), low_i)
        r = real + 1j * imag
        return r[:, 0] if vector else r


def _two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def _accumulate(hi, lo, d):
    sr, er = _two_sum(jnp.real(hi), jnp.real(d))
    si, ei = _two_sum(jnp.imag(hi), jnp.imag(d))
    er, ei = er + jnp.real(lo), ei + jnp.imag(lo)
    hr, lr = _two_sum(sr, er)
    hj, lj = _two_sum(si, ei)
    return hr + 1j * hj, lr + 1j * lj


def refined(sol, residual, max_steps=MAX_STEPS):
    """A ``custom_linear_solve`` solver: ``sol(b)`` refined on ``residual(b, hi, lo)``."""

    def solve(_matvec, b):
        hi = sol(b)
        zero = jnp.zeros_like(hi)

        def body(state):
            step, hi, lo, previous, _ = state
            d = sol(residual(b, hi, lo))
            size = jnp.abs(hi)
            smallest = FLOOR * jnp.max(size, initial=0.0)  # initial: an empty solve (no noise detector)
            moved = jnp.abs(d)
            change = jnp.max(jnp.where(moved > smallest, moved / jnp.maximum(size, smallest), 0.0), initial=0.0)
            hi, lo = _accumulate(hi, lo, d)
            done = (change <= EPS) | (change * change <= EPS * previous)
            done |= (step > 0) & (change <= STALLED) & (change > 0.5 * previous)
            return step + 1, hi, lo, change, done

        def cond(state):
            return (state[0] < max_steps) & ~state[4]

        state = (jnp.int32(0), hi, zero, jnp.float64(1.0), jnp.bool_(False))
        _, hi, lo, _, _ = lax.while_loop(cond, body, state)
        return hi + lo

    return solve
