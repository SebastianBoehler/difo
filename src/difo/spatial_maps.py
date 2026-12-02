"""Sampled amplitude/phase screens and spatial detector beat operators."""

import numpy as np

from . import spatial


def _grid(x, y, screen):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    screen = np.asarray(screen)
    for axis in (x, y):
        if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0):
            raise ValueError("both grid axes must be finite, increasing 1-D arrays")
    if screen.shape != (len(y), len(x)) or not np.all(np.isfinite(screen)):
        raise ValueError("screen must be finite and have shape (len(y), len(x))")
    return x, y, screen


def _axis_products(axis, q_in, q_out, order, wavelength):
    a = spatial.hg_1d(axis, q_in, wavelength, order=order)
    b = a if q_in == q_out else spatial.hg_1d(axis, q_out, wavelength, order=order)
    steps = np.diff(axis)
    weight = 0.5 * (np.r_[0, steps] + np.r_[steps, 0])
    count = order + 1
    return (b.conj()[:, :, None] * a[:, None, :] * weight[:, None, None]).reshape(len(axis), count * count)


def screen_from_opd(opd, amplitude=1.0, *, wavelength=1.064e-6, phase_factor=1.0):
    """Build a complex field screen from path difference in metres.

    With the exp(+iωt) convention, a positive optical delay adds negative
    phase. Pass phase_factor=2 for a caller-supplied reflective height map at
    normal incidence; this helper does not infer a component's coordinates.
    """
    if not np.isfinite(wavelength) or wavelength <= 0 or not np.isfinite(phase_factor):
        raise ValueError("wavelength must be positive and phase factor finite")
    if np.iscomplexobj(opd):
        raise ValueError("OPD must be real")
    phase = (-2 * np.pi * phase_factor / wavelength) * np.asarray(opd, dtype=float)
    phase, amp = np.broadcast_arrays(phase, np.asarray(amplitude))
    screen = np.empty(phase.shape, dtype=np.complex128)
    np.cos(phase, out=screen.real)
    np.sin(phase, out=screen.imag)
    screen *= amp
    return screen


def project_screen(x, y, screen, q_in, q_out=None, *, order=0, wavelength=1.064e-6, q_y_in=None, q_y_out=None):
    """Project a sampled complex field multiplier/aperture onto HG modes.

    Screen shape is (ny, nx). Set it to amplitude*exp(i*phase), not power.
    Uses product trapezoidal weights and separable HG products. Check grid
    extent/resolution when a screen has discontinuities or high spatial
    frequencies. At present this helper is NumPy-only.
    """
    order = spatial._order(order)
    x, y, screen = _grid(x, y, screen)
    q_in = complex(q_in)
    same_target = q_out is None
    q_out = q_in if same_target else complex(q_out)
    q_y_in = q_in if q_y_in is None else complex(q_y_in)
    q_y_out = (q_y_in if same_target else q_out) if q_y_out is None else complex(q_y_out)
    bx = _axis_products(x, q_in, q_out, order, wavelength)
    by = _axis_products(y, q_y_in, q_y_out, order, wavelength)
    # Contract over each spatial axis before gathering the triangular modes,
    # instead of materializing a (ny*nx) by number-of-modes design matrix.
    all_pairs = by.T @ (screen @ bx)
    nx, ny = spatial._axes(order)
    yids = (order + 1) * ny[:, None] + ny
    xids = (order + 1) * nx[:, None] + nx
    return all_pairs[yids, xids]


def detector_matrix(x, y, weight, q, *, order=0, wavelength=1.064e-6, q_y=None):
    """Beat matrix for a real spatial detector weight, e.g. signed split DC."""
    if np.iscomplexobj(weight):
        raise ValueError("detector weight must be real")
    return project_screen(x, y, weight, q, order=order, wavelength=wavelength, q_y_in=q_y, q_y_out=q_y)


def detector_beat(left, right, matrix):
    """Compute left.conj() @ matrix @ right; sum/demodulate beats externally."""
    return np.einsum("...i,...ij,...j->...", np.asarray(left).conj(), matrix, right, optimize=True)
