"""NumPy optical objectives and their output cotangents for ``difo.value_and_grad``."""

from math import prod

import numpy as np

from ._compensated import complex_dot
from .components import EPSILON_0C


def mean_log_noise(carrier, signal, noise):
    """Mean natural log of quantum noise over all sweep points and noise detectors."""
    batch = carrier.shape[:-2]
    flat = noise.reshape(batch + (prod(noise.shape[len(batch) :]),))
    value = np.log(flat).mean(axis=-1)
    return value, (np.zeros_like(carrier), np.zeros_like(signal), 1 / flat.shape[-1] / noise)


def mean_power(port):
    """Return an objective for the mean optical power at one carrier port."""
    scale = 0.5 * EPSILON_0C

    def loss(carrier, signal, noise):
        field = carrier[..., port, :]
        value = scale * (np.abs(field) ** 2).mean(axis=-1)
        ct = np.zeros_like(carrier)
        ct[..., port, :] = 2 * scale / field.shape[-1] * np.conj(field)
        return value, (ct, np.zeros_like(signal), np.zeros_like(noise))

    return loss


class MeanLogSensitivity:
    """Mean log noise divided by signal magnitude for one port or a balanced readout.

    Pass a carrier port index or a pair of port indices. A balanced readout subtracts
    the second demodulated signal from the first. ``noise_detector`` selects the
    quantum-noise spectrum aligned with that readout.
    """

    def __init__(self, ports, *, noise_detector=0):
        ports = np.atleast_1d(ports)
        if ports.ndim != 1 or len(ports) not in (1, 2) or ports.dtype.kind not in "iu":
            raise ValueError("Expected one or two integer carrier port indices")
        self.ports = ports.astype(np.intp)
        self.noise_detector = noise_detector

    def _readout(self, carrier, signal, noise):
        n = carrier.shape[-2]
        ports = self.ports
        fields = carrier[..., ports, :]
        ports = ports % n
        upper, lower = signal[..., ports, :], signal[..., n + ports, :]
        # conj(E) upper + E lower at each port; a balanced readout subtracts the second.
        # Summed in double-double and rounded once: the difference of two nearly equal
        # photodiode signals keeps every digit the fields carry.
        terms = [(1.0, np.conj(fields[..., 0, :]), upper[..., 0, :]), (1.0, fields[..., 0, :], lower[..., 0, :])]
        if len(ports) == 2:
            terms += [(-1.0, np.conj(fields[..., 1, :]), upper[..., 1, :]), (-1.0, fields[..., 1, :], lower[..., 1, :])]
        transfer = complex_dot(*terms)
        batch = carrier.shape[:-2]
        points = transfer.shape[-1]
        spectrum = noise.reshape(batch + (prod(noise.shape[len(batch) :]) // points, points))
        return fields, upper, lower, transfer, spectrum, ports

    def value(self, carrier, signal, noise):
        """Evaluate the per-design loss without constructing cotangents."""
        _, _, _, transfer, spectrum, _ = self._readout(carrier, signal, noise)
        return np.mean(np.log(spectrum[..., self.noise_detector, :] / np.abs(transfer)), axis=-1)

    def __call__(self, carrier, signal, noise):
        fields, upper, lower, transfer, spectrum, ports = self._readout(carrier, signal, noise)
        mag = np.abs(transfer)
        points = mag.shape[-1]
        bar = -np.conj(transfer / mag) / mag / points
        bar = np.stack((bar, -bar), axis=-2) if len(ports) == 2 else bar[..., None, :]
        cbar = np.conj(bar * upper) + bar * lower
        if carrier.shape[-1] == 1:
            cbar = cbar.sum(axis=-1, keepdims=True)
        ct_c, ct_s, ct_n = (np.zeros_like(v) for v in (carrier, signal, spectrum))
        np.add.at(ct_c, (..., ports, slice(None)), cbar)
        np.add.at(ct_s, (..., ports, slice(None)), bar * np.conj(fields))
        np.add.at(ct_s, (..., ports + carrier.shape[-2], slice(None)), bar * fields)
        noise_spectrum = spectrum[..., self.noise_detector, :]
        ct_n[..., self.noise_detector, :] = 1 / points / noise_spectrum
        value = np.mean(np.log(noise_spectrum / mag), axis=-1)
        return value, (ct_c, ct_s, ct_n.reshape(noise.shape))
