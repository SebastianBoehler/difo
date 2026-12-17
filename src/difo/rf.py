"""Finite radio-frequency harmonics for optical port networks.

The last field axis is ordered from -order to +order. Phasors use exp(+iωt).
All phases are radians. Coefficients outside the chosen band are discarded.
"""

from operator import index

import numpy as np

from .spatial import _xp


def phase_modulator(depth, order, *, phase=0.0):
    """Field coupling for exp(i depth cos(Ωt + phase)). Requires SciPy for Bessel coefficients."""
    from scipy.special import jv

    order = index(order)
    if order < 0 or not np.isscalar(depth) or not np.isreal(depth) or not np.isfinite(depth):
        raise ValueError("expected a finite real modulation depth and nonnegative order")
    xp = _xp(phase)
    harmonics = np.arange(-order, order + 1)
    shift = harmonics[:, None] - harmonics
    return (1j**shift * jv(shift, depth)) * xp.exp(1j * phase * shift)


def demodulate(fields, *, harmonic=1, phase=0.0):
    """Return I + iQ, with I twice the mean intensity times the reference cosine.

    Q uses the negative sine. Use field amplitudes in square-root watts for watts.
    """
    xp = _xp(fields, phase)
    fields = xp.asarray(fields)
    k = index(harmonic)
    if not fields.ndim or fields.shape[-1] % 2 != 1 or not 0 < k < fields.shape[-1]:
        raise ValueError("expected an odd harmonic axis with at least one beat pair")
    beat = xp.sum(fields[..., k:] * fields[..., :-k].conj(), axis=-1)
    return 2 * beat * xp.exp(-1j * phase)


def pdh_reflection(incident, detuning, spacing, *, r_in, r_end, phase=0.0):
    """Pound-Drever-Hall I/Q for a lossless-input two-mirror cavity.

    incident is a vector of RF fields. detuning and spacing are the carrier
    round-trip phase and RF round-trip phase increment. r_in and r_end
    are real, positive amplitude reflectivities.
    """
    xp = _xp(incident, detuning, spacing, r_in, r_end, phase)
    incident = xp.asarray(incident)
    if incident.ndim != 1 or incident.size % 2 != 1:
        raise ValueError("expected a symmetric vector of incident RF harmonics")
    if xp is np and not (0 <= r_in < 1 and 0 <= r_end <= 1):
        raise ValueError("expected 0 <= r_in < 1 and 0 <= r_end <= 1")
    harmonics = xp.arange(incident.size) - incident.size // 2
    angle = xp.asarray(detuning)[..., None] - xp.asarray(spacing)[..., None] * harmonics
    returned = r_end * xp.exp(1j * angle)
    reflected = incident * (r_in - returned) / (1 - r_in * returned)
    return demodulate(reflected, phase=phase)
