"""Experimental fixed-photon-number simulation of passive linear optics.

This module models quantum photon occupations. It is separate from classical
carrier/sideband and quantum-noise models in the interferometer solver.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import comb
from operator import index

import numpy as np

from .spatial import _xp


def _occupations(modes, photons):
    for labels in combinations_with_replacement(range(modes), photons):
        yield tuple(np.bincount(labels, minlength=modes))


def _patterns(patterns):
    patterns = tuple(tuple(index(n) for n in p) for p in patterns)
    if not patterns or not patterns[0] or len(set(patterns)) != len(patterns):
        raise ValueError("supply distinct nonempty occupation patterns")
    if any(len(p) != len(patterns[0]) or min(p) < 0 for p in patterns):
        raise ValueError("occupations must have a common mode count and be nonnegative")
    return patterns


def _fixed_array(value):
    arr = np.asarray(value)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class FockPlan:
    """A fixed photon sector, with one or more coherent input occupations.

    Matrix element `transfer[j, i]` maps one photon from input i to output j.
    A passive map should be unitary or an isometry if extra output modes are
    included. A contraction gives subnormalized amplitudes for its no-loss
    branch alone; use vacuum_loss to retain the loss outcomes.
    """

    inputs: tuple
    occupations: tuple
    _positions: np.ndarray
    _normalizers: np.ndarray
    _steps: tuple

    @classmethod
    def prepare(cls, input_occupations, *, output_modes=None):
        patterns = _patterns(input_occupations)
        inputs = len(patterns[0])
        outputs = inputs if output_modes is None else index(output_modes)
        photons = sum(patterns[0])
        if any(sum(p) != photons for p in patterns):
            raise ValueError("all input patterns must have the same total photon number")
        if not 1 <= outputs <= 64 or inputs > 64 or photons > 16:
            raise ValueError("this few-photon plan supports at most 64 modes and 16 photons")
        if comb(outputs + photons, photons) * outputs > 2_000_000:
            raise ValueError("requested sector is too large for the dense recurrence plan")
        if len(patterns) * comb(outputs + photons - 1, photons) * outputs > 2_000_000:
            raise ValueError("too many coherent input patterns for this output sector")

        parent = ((0,) * outputs,)
        steps = []
        for n in range(1, photons + 1):
            states = tuple(_occupations(outputs, n))
            lookup = dict(zip(parent, range(len(parent))))
            prev = np.zeros((len(states), outputs), dtype=np.int32)
            for k, row in enumerate(states):
                for i, count in enumerate(row):
                    if count:
                        prev[k, i] = lookup[row[:i] + (count - 1,) + row[i + 1 :]]
            steps.append((_fixed_array(prev), _fixed_array(np.sqrt(states))))
            parent = states

        positions = [np.repeat(np.arange(inputs), p) for p in patterns]
        norms = [[np.sqrt(k) for n in p for k in range(1, n + 1)] for p in patterns]
        return cls(patterns, parent, _fixed_array(positions), _fixed_array(norms), tuple(steps))

    def evolve(self, transfer, coefficients=None):
        """Return the complex output ket, with JAX jit/vmap/grad for fixed occupations."""
        if coefficients is None:
            if len(self.inputs) != 1:
                raise ValueError("supply a complex coefficient for each input pattern")
            coefficients = [1]
        xp = _xp(transfer, coefficients)
        u = xp.asarray(transfer, dtype=xp.complex128)
        coeff = xp.asarray(coefficients, dtype=xp.complex128)
        if coeff.shape != (len(self.inputs),):
            raise ValueError("input coefficient shape does not match the prepared sector")
        return self.transition(u) @ coeff

    def transition(self, transfer):
        """Return the output-by-input Fock matrix for the prepared occupations."""
        xp = _xp(transfer)
        u = xp.asarray(transfer, dtype=xp.complex128)
        if u.shape != (len(self.occupations[0]), len(self.inputs[0])):
            raise ValueError("transfer shape does not match the prepared sector")
        columns = xp.ones((len(self.inputs), 1), dtype=xp.complex128)
        for k, (inds, roots) in enumerate(self._steps):
            scale = u[:, self._positions[:, k]].T / self._normalizers[:, k, None]
            columns = xp.sum(columns[:, inds] * roots * scale[:, None, :], axis=-1)
        return columns.T


def coherent_state(alpha, *, cutoff=16):
    """Prepare a truncated single-mode coherent ket without renormalizing."""
    cutoff = index(cutoff)
    if not 0 <= cutoff <= 16:
        raise ValueError("the photon cutoff must lie between zero and sixteen")
    xp = _xp(alpha)
    alpha = xp.asarray(alpha, dtype=xp.complex128)
    if alpha.ndim:
        raise ValueError("alpha must be scalar; use vmap to batch")
    if xp is np and not np.isfinite(alpha):
        raise ValueError("alpha must be finite")
    coeff = [xp.exp(-0.5 * xp.abs(alpha) ** 2).astype(xp.complex128)]
    for n in range(1, cutoff + 1):
        coeff.append(coeff[-1] * (alpha / np.sqrt(n)))
    return tuple((n,) for n in range(cutoff + 1)), xp.stack(coeff)


def squeezed_vacuum(strength, phase=0.0, *, pairs=8, two_mode=False):
    """Truncated single- or two-mode squeezed vacuum in the Fock basis.

    Pair cutoff is inclusive. Coefficients are not renormalized: their norm
    records the retained probability. This prepares from vacuum, not an
    in-circuit squeezer acting on an arbitrary input.
    """
    pairs = index(pairs)
    if not 0 <= pairs <= 8:
        raise ValueError("the pair cutoff must lie between zero and eight")
    xp = _xp(strength, phase)
    r, phi = (xp.asarray(x, dtype=xp.float64) for x in (strength, phase))
    if r.ndim or phi.ndim:
        raise ValueError("strength and phase must be scalar; use vmap to batch")
    t = -xp.exp(1j * phi) * xp.tanh(r)
    inv_cosh = 2 * xp.exp(-xp.abs(r)) / (1 + xp.exp(-2 * xp.abs(r)))
    # Repeated multiplication gives the polynomial derivative at zero.
    coeff = xp.cumprod(xp.concatenate((xp.ones((1,), dtype=xp.complex128), xp.broadcast_to(t, (pairs,)))))
    if two_mode:
        return tuple((n, n) for n in range(pairs + 1)), inv_cosh * coeff
    weights = xp.asarray([np.sqrt(comb(2 * n, n)) / 2**n for n in range(pairs + 1)])
    return tuple((2 * n,) for n in range(pairs + 1)), xp.sqrt(inv_cosh) * weights * coeff


def vacuum_loss(transfer, efficiency):
    """Append one vacuum loss output per physical output of a passive transfer.

    Efficiencies are power transmissivities in [0, 1]. Number counting can
    ignore the appended outputs to sum over all unobserved loss outcomes.
    """
    xp = _xp(transfer, efficiency)
    u = xp.asarray(transfer)
    eta = xp.asarray(efficiency, dtype=xp.float64)
    if u.ndim != 2 or eta.shape != (u.shape[0],):
        raise ValueError("supply one loss efficiency per output mode")
    if xp is np and (not np.isfinite(eta).all() or np.any((eta < 0) | (eta > 1))):
        raise ValueError("loss efficiencies must lie between zero and one")
    return xp.concatenate((xp.sqrt(eta[:, None]) * u, xp.sqrt(1 - eta[:, None]) * u), axis=0)


def phase_diffusion(occupations, density, variance):
    """Apply independent Gaussian random phase noise to each mode of a density matrix.

    Input variance is in radians squared. The channel preserves populations
    and attenuates coherence by the characteristic function of the phase.
    """
    patterns = _patterns(occupations)
    xp = _xp(density, variance)
    rho, var = xp.asarray(density), xp.asarray(variance, dtype=xp.float64)
    if rho.shape != (len(patterns),) * 2 or var.shape != (len(patterns[0]),):
        raise ValueError("density or phase-noise variance has incompatible dimensions")
    if xp is np and (not np.isfinite(var).all() or np.any(var < 0)):
        raise ValueError("phase-noise variances must be finite and nonnegative")
    occ = xp.asarray(patterns, dtype=xp.float64)
    delta = occ[:, None, :] - occ[None, :, :]
    return rho * xp.exp(-0.5 * (delta**2 @ var))


def _measurement(occupations, ket):
    patterns = _patterns(occupations)
    vec = np.asarray(ket, dtype=complex)
    if vec.shape != (len(patterns),) or not np.isfinite(vec).all():
        raise ValueError("supply one finite ket coefficient per occupation")
    return patterns, vec


def group_counts(occupations, ket, groups):
    """Photon number probabilities for disjoint groups of modes; omit unobserved modes."""
    patterns, vec = _measurement(occupations, ket)
    groups = tuple(tuple(index(i) for i in g) for g in groups)
    flat = [i for g in groups for i in g]
    if any(not g for g in groups) or len(flat) != len(set(flat)) or any(not 0 <= i < len(patterns[0]) for i in flat):
        raise ValueError("groups must be nonempty and contain disjoint valid mode indices")
    result = {}
    for p, power in zip(patterns, abs(vec) ** 2):
        key = tuple(sum(p[i] for i in g) for g in groups)
        result[key] = result.get(key, 0.0) + float(power)
    return result


def condition(occupations, ket, counts):
    """Project onto exact per-mode counts, returning unmeasured occupations, ket, probability."""
    patterns, vec = _measurement(occupations, ket)
    counts = {index(i): index(n) for i, n in counts.items()}
    if any(not 0 <= i < len(patterns[0]) or n < 0 for i, n in counts.items()):
        raise ValueError("measured mode indices and counts must be valid")
    keep = [i for i in range(len(patterns[0])) if i not in counts]
    mask = [k for k, p in enumerate(patterns) if all(p[i] == n for i, n in counts.items())]
    filtered = vec[mask]
    probability = float(np.vdot(filtered, filtered).real)
    if not probability:
        raise ValueError("cannot condition on a zero-probability event")
    return tuple(tuple(patterns[k][i] for i in keep) for k in mask), filtered / np.sqrt(probability), probability
