"""Projected single- and two-mode Fock squeezing gates."""

from dataclasses import dataclass
from math import factorial, prod, sqrt
from operator import index

import numpy as np

from .fock import _fixed_array, _patterns
from .spatial import _xp


@dataclass(frozen=True)
class SqueezingPlan:
    """Reusable geometry for a squeezing gate on an explicit Fock basis."""

    _rows: np.ndarray
    _cols: np.ndarray
    _powers: np.ndarray
    _weights: np.ndarray
    _orders: np.ndarray
    _max_power: int
    _dest: tuple
    _active: tuple
    _dimension: int

    @classmethod
    def prepare(cls, occupations, mode, other_mode=None):
        patterns = _patterns(occupations)
        mode = index(mode)
        other = None if other_mode is None else index(other_mode)
        if other == mode:
            raise ValueError("two-mode squeezing requires distinct modes")
        if not 0 <= mode < len(patterns[0]) or (other is not None and not 0 <= other < len(patterns[0])):
            raise ValueError("squeezed mode indices are out of range")
        dimension = len(patterns)
        modes = (mode,) if other is None else (mode, other)
        step = 2 if other is None else 1
        limit = max(sum(n) for n in patterns)
        if dimension > 160 or limit > 16:
            raise ValueError("squeezing supports at most 160 occupations and 16 total photons")
        lookup = {p: i for i, p in enumerate(patterns)}
        # Normal ordering inserts intermediate lowered states in the same
        # basis. The complete global cutoff space has this closure property.
        for occ in patterns:
            if all(occ[m] >= step for m in modes):
                lower = tuple(x - (step if m in modes else 0) for m, x in enumerate(occ))
                if lower not in lookup:
                    raise ValueError("occupations must be closed under lowering the squeezed modes")
        # Spectator occupations are conserved. Compute each active transition once.
        active = [tuple(p[m] for m in modes) for p in patterns]
        templates = tuple(dict.fromkeys(active))
        ids = {p: i for i, p in enumerate(templates)}
        labels = {}
        groups = []
        for p in patterns:
            spectators = tuple(x for i, x in enumerate(p) if i not in modes)
            sector = p[mode] % 2 if other is None else p[mode] - p[other]
            groups.append(labels.setdefault((spectators, sector), len(labels)))
        groups = np.asarray(groups)
        dest = np.nonzero(groups[:, None] == groups)
        indices = np.array([ids[p] for p in active])
        patterns = templates
        modes = tuple(range(len(modes)))
        lookup = ids
        rows, cols, powers, weights, orders = [], [], [], [], []
        for j, occupation in enumerate(patterns):
            orders.append(sum(occupation[m] for m in modes) + (0.5 if step == 2 else 1))
            for k in range(1, (limit - sum(occupation)) // 2 + 1):
                target = tuple(x + (step * k if m in modes else 0) for m, x in enumerate(occupation))
                row = lookup.get(target)
                if row is not None:
                    rows.append(row)
                    cols.append(j)
                    powers.append(k)
                    ladder = prod(factorial(target[m]) // factorial(occupation[m]) for m in modes)
                    weights.append(sqrt(ladder) / (factorial(k) * (2**k if step == 2 else 1)))
        return cls(
            _fixed_array(np.array(rows, dtype=np.intp)),
            _fixed_array(np.array(cols, dtype=np.intp)),
            _fixed_array(np.array(powers, dtype=np.intp)),
            _fixed_array(weights),
            _fixed_array(orders),
            max(powers, default=0),
            tuple(_fixed_array(a) for a in dest),
            tuple(_fixed_array(indices[a]) for a in dest),
            dimension,
        )

    def matrix(self, strength, phase=0.0):
        """Return P S(r, phase) P via the normal-ordered expansion.

        P is the finite occupation projection. No amplitude is reflected
        back from the cutoff. The matrix is not generally unitary after
        truncation; the lost weight is retained as a trace or norm deficit.
        Fixed plans support JAX jit/vmap/grad in strength and phase.
        """
        xp = _xp(strength, phase)
        r, phi = (xp.asarray(x, dtype=xp.float64) for x in (strength, phase))
        if r.ndim or phi.ndim:
            raise ValueError("strength and phase must be scalar; use vmap to batch")
        if xp is np and not (np.isfinite(r) and np.isfinite(phi)):
            raise ValueError("strength and phase must be finite")
        z = -xp.exp(1j * phi) * xp.tanh(r)
        powers = [xp.ones((), dtype=xp.complex128)]
        for _ in range(self._max_power):
            powers.append(powers[-1] * z)
        values = xp.stack(powers)[self._powers] * self._weights
        parity = 1 - 2 * (self._powers % 2)
        identity = xp.eye(len(self._orders), dtype=xp.complex128)
        if xp is np:
            raise_factor = identity.copy()
            lower_factor = identity
            raise_factor[self._rows, self._cols] = values
            lower_factor[self._cols, self._rows] = parity * values.conj()
        else:
            raise_factor = identity.at[self._rows, self._cols].set(values)
            lower_factor = identity.at[self._cols, self._rows].set(parity * values.conj())
        e = xp.exp(-xp.abs(r))
        inv_cosh = 2 * e / (1 + e**2)
        template = (raise_factor * inv_cosh**self._orders) @ lower_factor
        if self._dimension == len(self._orders):
            return template
        result = xp.zeros((self._dimension, self._dimension), dtype=template.dtype)
        if xp is np:
            result[self._dest] = template[self._active]
            return result
        return result.at[self._dest].set(template[self._active])
