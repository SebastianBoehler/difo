"""Experimental seeded Gaussian tracing for aligned free-space and thin-lens trains."""

from dataclasses import dataclass

import numpy as np

from .spatial import modes


@dataclass(frozen=True)
class Drift:
    """Free space in metres."""

    length: float


@dataclass(frozen=True)
class ThinLens:
    """Ideal thin lens in air; use a different sagittal focal length if astigmatic."""

    f_x: float
    f_y: float | None = None


@dataclass(frozen=True)
class TracedPath:
    """Gaussian basis and cumulative mode phases at the input and after each element."""

    beams: np.ndarray
    gouy: np.ndarray
    gain: np.ndarray
    step_gain: np.ndarray

    def propagate(self, amplitudes):
        """Return coherent fields with final axes (plane, mode), including the launch plane."""
        fields = np.asarray(amplitudes, dtype=complex)
        count = self.gain.shape[-1]
        if not fields.ndim or fields.shape[-1] != count:
            raise ValueError(f"amplitudes must provide {count} modes on the last axis")
        return fields[..., None, :] * self.gain

    def links(self, ports):
        """Return forward links for a PortNetwork using one unique node per plane."""
        ports = tuple(ports)
        if len(ports) != len(self.beams) or len(set(ports)) != len(ports):
            raise ValueError("supply one distinct port for each traced plane")
        return list(zip(ports[:-1], ports[1:], self.step_gain))


def trace_path(elements, *, q_x, order=0, q_y=None):
    """Trace an explicit optical train from the input q parameters.

    Uses vacuum free-space propagation and ideal separable thin lenses, with
    the fundamental Gouy phase factored out. Lens multiplies the field by
    a quadratic wavefront phase, changing the local q without mixing modes
    in the continuously matched basis. No apertures, offsets or cavities are
    inferred by this routine.
    """
    axes = np.array(modes(order)).T
    q = np.array([q_x, q_x if q_y is None else q_y], dtype=complex)
    if q.shape != (2,) or not np.isfinite(q).all() or np.any(q.imag <= 0):
        raise ValueError("input q must be finite with positive imaginary parts")
    beams = [q]
    steps = []
    for element in elements:
        if isinstance(element, Drift):
            length = float(element.length)
            if not np.isfinite(length) or length < 0:
                raise ValueError("drift length must be finite and nonnegative")
            # Difference of positive-branch atan values without subtracting
            # two nearly equal angles when the beam is far from its waist.
            n = q + length
            phase = np.arctan2(length * q.imag, q.real * n.real + q.imag**2)
            q = n
        elif isinstance(element, ThinLens):
            f = np.array([element.f_x, element.f_x if element.f_y is None else element.f_y], dtype=float)
            if np.isnan(f).any() or np.any(f == 0):
                raise ValueError("lens focal length must be nonzero; infinity gives no focusing")
            d = 1 - q / f
            # For a real lossless ABCD transform, use Im(q)/|Cq+D|²
            # directly instead of taking the imaginary part of a division.
            q = (q / d).real + 1j * (q.imag / np.abs(d) ** 2)
            phase = np.zeros(2)
        else:
            raise TypeError("expected Drift or ThinLens")
        if not np.isfinite(q).all() or np.any(q.imag <= 0):
            raise ValueError("traced q is outside the finite positive imaginary range")
        beams.append(q)
        steps.append(phase)
    increments = np.asarray(steps, dtype=float).reshape(-1, 2)
    gouy = np.vstack(([0, 0], np.cumsum(increments, axis=0)))
    phases = np.exp(1j * (gouy @ axes))
    transfers = np.exp(1j * (increments @ axes))
    arrays = np.asarray(beams), gouy, phases, transfers
    for a in arrays:
        a.setflags(write=False)
    return TracedPath(*arrays)
