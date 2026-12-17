"""Small cutoff density matrices and composable quantum channels."""

from functools import cached_property, lru_cache
from math import comb
from operator import index

import numpy as np

from .fock import FockPlan, _fixed_array, _occupations, phase_diffusion
from .spatial import _xp


class FockSpace:
    """Dense NumPy Fock basis with a global photon cutoff.

    Occupations are ordered by total photon number. The vacuum is always
    first. Cross-sector coherences are retained. The space is deliberately
    limited to small density matrices; this is not a scalable open-system
    dynamics backend.
    """

    def __init__(self, modes, *, cutoff):
        modes, cutoff = index(modes), index(cutoff)
        if not 1 <= modes <= 16 or not 0 <= cutoff <= 16 or comb(modes + cutoff, cutoff) > 160:
            raise ValueError("the density basis supports at most 16 modes, 16 total photons and 160 occupations")
        self._modes, self._cutoff = modes, cutoff

    @property
    def modes(self):
        return self._modes

    @property
    def cutoff(self):
        return self._cutoff

    @cached_property
    def occupations(self):
        return tuple(p for n in range(self.cutoff + 1) for p in _occupations(self.modes, n))

    @cached_property
    def _index(self):
        return {p: i for i, p in enumerate(self.occupations)}

    @cached_property
    def _sectors(self):
        return tuple(FockPlan.prepare(tuple(_occupations(self.modes, n))) for n in range(self.cutoff + 1))

    def _density(self, value):
        xp = _xp(value)
        rho = xp.asarray(value, dtype=complex)
        if rho.shape != (len(self.occupations),) * 2 or (xp is np and not np.isfinite(rho).all()):
            raise ValueError("density matrix must be finite and match this Fock basis")
        return rho

    def density(self, ket):
        """Form a density matrix from coefficients in this space; retain their weight."""
        ket = np.asarray(ket, dtype=complex)
        if ket.shape != (len(self.occupations),) or not np.isfinite(ket).all():
            raise ValueError("ket must be finite and match this Fock basis")
        return np.outer(ket, ket.conj())

    def passive(self, density, transfer):
        """Apply a unitary mode transfer, retaining coherences across photon sectors."""
        rho = self._density(density)
        u = np.asarray(transfer, dtype=complex)
        eye = np.eye(self.modes)
        if u.shape != eye.shape or not np.allclose(u.conj().T @ u, eye, atol=1e-12, rtol=0):
            raise ValueError("passive evolution requires a unitary mode matrix")
        left, result = np.empty_like(rho), np.empty_like(rho)
        blocks = []
        start = 0
        for sector in self._sectors:
            stop = start + len(sector.occupations)
            block = sector.transition(u)
            left[start:stop] = block @ rho[start:stop]
            blocks.append((slice(start, stop), block))
            start = stop
        for columns, block in blocks:
            result[:, columns] = left[:, columns] @ block.conj().T
        return result

    @lru_cache(maxsize=32)
    def prepare_squeezing(self, mode, other_mode=None):
        """Prepare a projected single- or two-mode squeezing gate."""
        from .fock_squeezing import SqueezingPlan

        return SqueezingPlan.prepare(self.occupations, mode, other_mode)

    def squeeze(self, density, mode, strength, phase=0.0, *, other_mode=None):
        """Apply squeezing to a density; preserve the weight lost at the cutoff."""
        rho = self._density(density)
        s = self.prepare_squeezing(mode, other_mode).matrix(strength, phase)
        return (s @ rho) @ s.conj().T

    def dephase(self, density, variance):
        """Apply independent Gaussian phase diffusion; variance is in radians squared."""
        return phase_diffusion(self.occupations, self._density(density), variance)

    @lru_cache(maxsize=32)
    def _downshift(self, mode, lost):
        src, dst, n = [], [], []
        for i, p in enumerate(self.occupations):
            if p[mode] >= lost:
                target = p[:mode] + (p[mode] - lost,) + p[mode + 1 :]
                src.append(i)
                dst.append(self._index[target])
                n.append(p[mode])
        return _fixed_array(src), _fixed_array(dst), _fixed_array(n), _fixed_array(np.sqrt([comb(q, lost) for q in n]))

    def loss(self, density, mode, efficiency):
        """Trace out an unobserved vacuum-loss output for one mode."""
        rho = self._density(density)
        mode, eta = index(mode), float(efficiency)
        if not 0 <= mode < self.modes or not 0 <= eta <= 1:
            raise ValueError("loss mode or efficiency is out of range")
        result = np.zeros_like(rho)
        for k in range(self.cutoff + 1):
            src, dst, n, factors = self._downshift(mode, k)
            weight = factors * eta ** ((n - k) / 2) * (1 - eta) ** (k / 2)
            result[np.ix_(dst, dst)] += rho[np.ix_(src, src)] * np.outer(weight, weight)
        return result

    def kraus(self, density, operators):
        """Apply a finite channel, checking that the supplied Kraus operators preserve trace."""
        rho = self._density(density)
        total = np.zeros_like(rho)
        result = np.zeros_like(rho)
        for operator in operators:
            k = self._density(operator)
            adj = k.conj().T
            total += adj @ k
            result += (k @ rho) @ adj
        if not np.allclose(total, np.eye(len(rho)), atol=1e-12, rtol=0):
            raise ValueError("Kraus operators must be trace preserving")
        return result

    def _selection(self, counts):
        counts = {index(i): index(n) for i, n in counts.items()}
        if any(not 0 <= i < self.modes or n < 0 for i, n in counts.items()):
            raise ValueError("measured mode indices and counts must be valid")
        return [k for k, p in enumerate(self.occupations) if all(p[i] == n for i, n in counts.items())]

    def pnr(self, density, counts):
        """Probability of exact photon counts on the measured modes."""
        rho = self._density(density)
        return float(np.sum(rho.diagonal()[self._selection(counts)]).real)

    def project(self, density, counts):
        """Return the normalized postmeasurement density and probability in the same basis."""
        rho = self._density(density)
        selected = self._selection(counts)
        probability = float(np.sum(rho.diagonal()[selected]).real)
        if probability <= 0:
            raise ValueError("cannot condition on a zero-probability event")
        result = np.zeros_like(rho)
        block = np.ix_(selected, selected)
        result[block] = rho[block] / probability
        return result, probability
