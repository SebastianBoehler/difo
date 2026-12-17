"""Propagate named stationary source spectra through a linear optical network."""

import numpy as np

from .spatial import _xp


def budget(transfer, spectra, *, cross=None):
    """Return individual auto-power spectra and the total output power spectrum.

    Each transfer maps one source amplitude to the measured output. Inputs
    are power per Hz. cross[(i, j)] is E[source_i conj(source_j)] per Hz.
    Frequencies are broadcast over the leading dimensions.
    """
    if not transfer or transfer.keys() != spectra.keys():
        raise ValueError("transfer and spectra must contain the same nonempty set of sources")
    cross = {} if cross is None else cross
    xp = _xp(*transfer.values(), *spectra.values(), *cross.values())
    contributions = {}
    for name, gain in transfer.items():
        power = xp.asarray(spectra[name])
        if xp.iscomplexobj(power) or (xp is np and (not np.isfinite(power).all() or np.any(power < 0))):
            raise ValueError(f"invalid power spectrum for {name}")
        contributions[name] = xp.abs(gain) ** 2 * power
    total = sum(contributions.values())
    for (a, b), value in cross.items():
        if a == b or a not in transfer or b not in transfer or (b, a) in cross:
            raise ValueError("specify each cross spectrum once between distinct sources")
        total = total + 2 * xp.real(transfer[a] * xp.asarray(value) * xp.conj(transfer[b]))
    if xp is np:
        if not np.isfinite(total).all():
            raise ValueError("non-finite noise transfer or spectrum")
        if cross:
            names = list(transfer)
            shape = np.shape(total)
            covariance = np.zeros((*shape, len(names), len(names)), complex)
            for i, name in enumerate(names):
                covariance[..., i, i] = spectra[name]
            for (a, b), value in cross.items():
                i, j = names.index(a), names.index(b)
                covariance[..., i, j] = value
                covariance[..., j, i] = np.conj(value)
            eigenvalues = np.linalg.eigvalsh(covariance)
            if np.any(eigenvalues[..., 0] < -1e-12 * eigenvalues[..., -1]):
                raise ValueError("source covariance must be positive semidefinite")
    return contributions, total
