"""Gaussian optical states in (x0,...,xN,p0,...,pN) order, [x,p]=2i.

Vacuum has unit variance. Complex mode amplitudes are (x + i p)/2.
JAX inputs support jit and gradients. Physical constraints on traced inputs
must be enforced by the caller.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

from .spatial import _xp


@dataclass(frozen=True)
class GaussianState:
    """First moments and symmetrized covariance of a multimode Gaussian state."""

    mean: np.ndarray
    covariance: np.ndarray

    def __post_init__(self):
        xp = _xp(self.mean, self.covariance)
        m, v = xp.asarray(self.mean), xp.asarray(self.covariance)
        if m.ndim != 1 or not m.size or m.size % 2 or v.shape != (m.size, m.size):
            raise ValueError("expected a length-2N mean and a 2N-by-2N covariance")
        if xp.iscomplexobj(m) or xp.iscomplexobj(v):
            raise ValueError("quadrature moments must be real")
        if xp is np:
            n = m.size // 2
            symplectic = np.eye(2 * n, k=n) - np.eye(2 * n, k=-n)
            if not np.isfinite(m).all() or not np.isfinite(v).all() or not np.allclose(v, v.T, rtol=0, atol=1e-12):
                raise ValueError("expected finite moments and symmetric covariance")
            if np.linalg.eigvalsh(v + 1j * symplectic)[0] < -1e-12:
                raise ValueError("covariance violates the uncertainty relation")
            m, v = m.copy(), v.copy()
            m.setflags(write=False)
            v.setflags(write=False)
        object.__setattr__(self, "mean", m)
        object.__setattr__(self, "covariance", v)

    @property
    def modes(self):
        return self.mean.size // 2

    @classmethod
    def vacuum(cls, modes):
        n = index(modes)
        if n < 1:
            raise ValueError("expected at least one mode")
        return cls(np.zeros(2 * n), np.eye(2 * n))

    def _mode(self, mode):
        i = index(mode)
        if not 0 <= i < self.modes:
            raise ValueError("mode index out of range")
        return i

    def _transform(self, matrix, noise=0):
        return GaussianState(matrix @ self.mean, matrix @ self.covariance @ matrix.T + noise)

    def passive(self, transfer):
        """Apply a unitary complex mode transfer."""
        xp = _xp(self.mean, transfer)
        u = xp.asarray(transfer)
        if u.shape != (self.modes, self.modes) or (
            xp is np and not np.allclose(u.conj().T @ u, np.eye(self.modes), atol=1e-12, rtol=0)
        ):
            raise ValueError("expected a unitary transfer with one row per mode")
        return self._transform(xp.block([[u.real, -u.imag], [u.imag, u.real]]))

    def displace(self, mode, amplitude):
        """Add a coherent amplitude to one optical mode."""
        xp = _xp(self.mean, amplitude)
        a = xp.asarray(amplitude)
        if a.ndim:
            raise ValueError("amplitude must be scalar")
        e = xp.eye(self.modes)[self._mode(mode)]
        shift = 2 * xp.concatenate((a.real * e, a.imag * e))
        return GaussianState(self.mean + shift, self.covariance)

    def squeeze(self, mode, strength, phase=0.0, *, other_mode=None):
        """Single- or two-mode squeezing with the phase convention of SqueezingPlan."""
        xp = _xp(self.mean, strength, phase)
        i = self._mode(mode)
        j = i if other_mode is None else self._mode(other_mode)
        if other_mode is not None and i == j:
            raise ValueError("two-mode squeezing requires distinct modes")
        if xp.ndim(strength) or xp.ndim(phase):
            raise ValueError("strength and phase must be scalars")
        eye = xp.eye(self.modes)
        swap = xp.outer(eye[i], eye[j])
        if i != j:
            swap = swap + swap.T
        diagonal = eye + (xp.cosh(strength) - 1) * (swap @ swap)
        mixing = -xp.sinh(strength) * xp.exp(1j * phase) * swap
        return self._transform(xp.block([[diagonal + mixing.real, mixing.imag], [mixing.imag, diagonal - mixing.real]]))

    def loss(self, mode, efficiency):
        """Mix one mode with vacuum at the given power transmission."""
        xp = _xp(self.mean, efficiency)
        if xp.ndim(efficiency) or (xp is np and not 0 <= efficiency <= 1):
            raise ValueError("efficiency must be between zero and one")
        mask = xp.tile(xp.eye(self.modes)[self._mode(mode)], 2)
        scale = 1 + (xp.sqrt(efficiency) - 1) * mask
        return GaussianState(
            scale * self.mean, scale[:, None] * self.covariance * scale + xp.diag((1 - efficiency) * mask)
        )

    def homodyne(self, mode, angle=0.0):
        """Mean and variance of x cos(angle) + p sin(angle), angle in radians."""
        xp = _xp(self.mean, angle)
        e = xp.eye(self.modes)[self._mode(mode)]
        direction = xp.concatenate((xp.cos(angle) * e, xp.sin(angle) * e))
        return direction @ self.mean, direction @ self.covariance @ direction

    def heterodyne(self, mode):
        """Mean and covariance of simultaneous quadrature estimates, including vacuum noise."""
        i = self._mode(mode)
        ids = np.array([i, i + self.modes])
        return self.mean[ids], self.covariance[ids[:, None], ids] + np.eye(2)

    def click_probability(self, mode):
        """Probability of one or more photons at an ideal threshold detector."""
        mean, cov = self.heterodyne(mode)
        xp = _xp(mean, cov)
        log_vacuum = xp.log(2.0) - 0.5 * (xp.linalg.slogdet(cov)[1] + mean @ xp.linalg.solve(cov, mean))
        return -xp.expm1(log_vacuum)
