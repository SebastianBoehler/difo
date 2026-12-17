"""Scalar paraxial Hermite–Gaussian optics, separate from the interferometer solver.

Vacuum wavelength and beam parameters q = z - z_waist + i*z_R are in metres.
The field envelope omits the longitudinal exp(-ikz) phase. Conventions follow
exp(+iωt), with positive Gouy phase and negative wavefront curvature phase.
"""

import cmath
import math
import operator
import sys
from functools import lru_cache

import numpy as np


def _xp(*values):
    # Literal and NumPy inputs stay on the host even if JAX is installed or loaded.
    jax = sys.modules.get("jax")
    if jax is not None and any(isinstance(v, (jax.Array, jax.core.Tracer)) for v in values):
        return jax.numpy
    return np


def _order(order):
    order = operator.index(order)
    if not 0 <= order <= 32:
        raise ValueError("order must be between 0 and 32")
    return order


@lru_cache(maxsize=33)
def _mode_ids(order):
    return tuple((n, k - n) for k in range(order + 1) for n in range(k, -1, -1))


def modes(order):
    """Return mode pairs (x order, y order) with x order + y order <= order."""
    return _mode_ids(_order(order))


def _beam(xp, q, wavelength):
    q = xp.asarray(q, dtype=xp.complex128)
    wavelength = xp.asarray(wavelength, dtype=xp.float64)
    if xp is np and (
        np.any(~np.isfinite(q)) or np.any(q.imag <= 0) or np.any(~np.isfinite(wavelength)) or np.any(wavelength <= 0)
    ):
        raise ValueError("q must be finite with positive imaginary part and wavelength must be positive and finite")
    inverse_q = 1 / q
    inv_radius = xp.sqrt(-xp.pi / wavelength * inverse_q.imag)
    curvature_phase = xp.pi / wavelength * inverse_q.real
    gouy = xp.arctan2(q.real, q.imag)
    return inv_radius, curvature_phase, gouy


def hg_1d(x, q, wavelength=1.064e-6, *, order=0):
    """Sample normalized H_0..H_order envelopes, last axis = mode.

    x, q and wavelength broadcast elementwise. JAX array arguments enable JIT
    and differentiation; order is static. JAX inputs must satisfy the physical
    domain (Im(q) > 0, wavelength > 0); validation is not performed in traces.
    """
    order = _order(order)
    xp = _xp(x, q, wavelength)
    r, curvature, gouy = _beam(xp, q, wavelength)
    x = xp.asarray(x, dtype=xp.float64)
    envelope = _envelopes(xp, x, r, order)
    phase = gouy[..., None] * (xp.arange(order + 1) + 0.5) - (curvature * x**2)[..., None]
    return envelope * xp.exp(1j * phase)


def _envelopes(xp, x, r, order):
    t = xp.sqrt(2.0) * r * x
    g = xp.sqrt(xp.sqrt(2 / xp.pi) * r) * xp.exp(-0.5 * t**2)
    basis = [g]
    if order:
        basis.append(xp.sqrt(2.0) * t * g)
        for n in range(2, order + 1):
            basis.append(np.sqrt(2 / n) * t * basis[-1] - np.sqrt((n - 1) / n) * basis[-2])
    return xp.stack(basis, axis=-1)


def hg_field(x, y, q, amplitudes, wavelength=1.064e-6, *, order=0, q_y=None):
    """Evaluate the scalar superposition at broadcastable (x, y) points.

    Coefficients use ``modes(order)`` and their squared magnitudes are powers.
    For independent beam axes pass q_y. Free propagation is q + distance on
    each axis in the moving basis; coefficients do not change in that basis.
    """
    order = _order(order)
    q_y = q if q_y is None else q_y
    xp = _xp(x, y, q, q_y, amplitudes, wavelength)
    ux = hg_1d(xp.asarray(x), q, wavelength, order=order)
    uy = hg_1d(xp.asarray(y), q_y, wavelength, order=order)
    nx, ny = _axes(order)
    amplitudes = xp.asarray(amplitudes)
    if not amplitudes.ndim or amplitudes.shape[-1] != len(nx):
        raise ValueError("last amplitude axis must contain exactly one entry per mode")
    if (
        amplitudes.ndim == 1
        and uy.ndim == 3
        and uy.shape[1] == 1
        and (ux.ndim == 2 or (ux.ndim == 3 and ux.shape[0] == 1))
    ):
        # An outer grid factors into two 1-D bases. No (height, width, modes) temporary.
        weights = xp.zeros((order + 1, order + 1), dtype=amplitudes.dtype)
        if xp is np:
            weights[ny, nx] = amplitudes
        else:
            weights = weights.at[ny, nx].set(amplitudes)
        return (uy[:, 0] @ weights) @ ux.reshape(-1, order + 1).T
    return xp.sum(ux[..., nx] * uy[..., ny] * amplitudes, axis=-1)


@lru_cache(maxsize=33)
def _axes(order):
    return tuple(np.asarray(axis, dtype=np.intp) for axis in zip(*_mode_ids(order)))


@lru_cache(maxsize=33)
def _weights(order):
    j = np.arange(order + 1)
    return j, np.sqrt(j[1:]), np.sqrt(j[1:-1] / j[2:])


def _centered_seed(q_in, q_out):
    """Cheap scalar setup for the common single-pair host API."""
    source, target = complex(q_in), complex(q_out)
    if not (cmath.isfinite(source) and cmath.isfinite(target) and source.imag > 0 and target.imag > 0):
        raise ValueError("q must be finite with positive imaginary part")
    inv_s, inv_t = 1 / source, 1 / target
    a, b = math.sqrt(-inv_s.imag), math.sqrt(-inv_t.imag)
    z = -(inv_s.imag + inv_t.imag) + 1j * (inv_s.real - inv_t.real)
    ps, pd = math.atan2(source.real, source.imag), math.atan2(target.real, target.imag)
    return a, b, z, ps, pd


def _overlap_axis(xp, q_in, q_out, order):
    # Factor out pi/lambda from the Gaussian integral. A centered co-propagating
    # change of basis is wavelength independent when both q values are supplied.
    if xp is np and np.isscalar(q_in) and np.isscalar(q_out):
        a, b, z, ps, pd = _centered_seed(q_in, q_out)
        if order == 0:
            return np.array([[cmath.sqrt(2 * a * b / z) * cmath.exp(0.5j * (ps - pd))]])
        z, ps, pd = np.asarray(z), np.asarray(ps), np.asarray(pd)
    else:
        a, cs, ps = _beam(xp, q_in, xp.pi)
        b, cd, pd = _beam(xp, q_out, xp.pi)
        z = a**2 + b**2 + 1j * (cs - cd)
    seed = xp.sqrt(2 * a * b / z)
    return _assemble_axis(xp, a, b, z, ps, pd, seed, order)


def _assemble_axis(xp, a, b, z, ps, pd, seed, order, linear=None):
    u, v, w = 2 * a**2 / z - 1, 2 * a * b / z, 2 * b**2 / z - 1
    # Coefficients of exp((u*t^2+w*s^2)/2 + v*s*t), in the normalized
    # generating basis s^n*t^m / sqrt(n!*m!). Build whole destination rows.
    j, root, sub = _weights(order)
    root, sub = xp.asarray(root), xp.asarray(sub)
    if xp is np:
        grid = _overlap_rows_numpy(u, v, w, root, sub, order, linear)
    else:
        grid = _overlap_rows_jax(xp, u, v, w, root, sub, order, linear)
    phase = xp.exp(1j * (ps[..., None] * (j + 0.5)))[..., None, :]
    phase_out = xp.exp(-1j * (pd[..., None] * (j + 0.5)))[..., :, None]
    return seed[..., None, None] * grid * phase * phase_out


def _overlap_rows_numpy(u, v, w, root, sub, order, linear):
    # One contiguous array; no per-row allocation/concatenation just to pad a zero.
    grid = np.zeros(u.shape + (order + 1, order + 1), dtype=np.complex128)
    grid[..., 0, 0] = 1
    if linear is None:
        for m in range(2, order + 1, 2):
            grid[..., 0, m] = u * sub[m - 2] * grid[..., 0, m - 2]
    else:
        for m in range(1, order + 1):
            grid[..., 0, m] = linear[0] / root[m - 1] * grid[..., 0, m - 1]
            if m > 1:
                grid[..., 0, m] += u * sub[m - 2] * grid[..., 0, m - 2]
    for n in range(1, order + 1):
        grid[..., n, 1:] = grid[..., n - 1, :-1] * (v[..., None] / root[n - 1] * root)
        if linear is not None:
            grid[..., n, :] += (linear[1][..., None] / root[n - 1]) * grid[..., n - 1, :]
        if n > 1:
            grid[..., n, :] += (w[..., None] * sub[n - 2]) * grid[..., n - 2, :]
    return grid


def _overlap_rows_jax(xp, u, v, w, root, sub, order, linear):
    first = [xp.ones_like(u)]
    for m in range(1, order + 1):
        right = xp.zeros_like(u) if m == 1 else u * sub[m - 2] * first[m - 2]
        if linear is not None:
            right = right + linear[0] * first[m - 1] / root[m - 1]
        first.append(right)
    rows = [xp.stack(first, axis=-1)]
    for n in range(1, order + 1):
        next_row = xp.concatenate(
            (xp.zeros_like(rows[0][..., :1]), rows[-1][..., :-1] * root),
            axis=-1,
        ) * (v[..., None] / root[n - 1])
        if linear is not None:
            next_row = next_row + (linear[1][..., None] / root[n - 1]) * rows[-1]
        if n > 1:
            next_row = next_row + (w[..., None] * sub[n - 2]) * rows[-2]
        rows.append(next_row)
    return xp.stack(rows, axis=-2)


def coupling_matrix(q_in, q_out, *, order=0, q_y_in=None, q_y_out=None):
    """Centered complex HG mode-mismatch operator, indexed [target, source].

    Co-propagating bases at the same physical plane; no tilt or displacement.
    Inputs broadcast over leading axes. A truncated operator need not be
    unitary: power not represented by the target basis is not optical loss.
    NumPy inputs validate the q domain. With JAX inputs, order is static.
    """
    order = _order(order)
    xp = _xp(q_in, q_out, q_y_in, q_y_out)
    x = _overlap_axis(xp, q_in, q_out, order)
    y = (
        x
        if q_y_in is None and q_y_out is None
        else _overlap_axis(
            xp,
            q_in if q_y_in is None else q_y_in,
            q_out if q_y_out is None else q_y_out,
            order,
        )
    )
    nx, ny = _axes(order)
    if xp is np and order >= 6:
        rows, cols, ix, iy = _parity_pairs(order)
        out = np.zeros((*np.broadcast_shapes(x.shape[:-2], y.shape[:-2]), len(nx), len(nx)), complex)
        out[..., rows, cols] = x[..., ix[0], ix[1]] * y[..., iy[0], iy[1]]
        return out
    return x[..., nx[:, None], nx] * y[..., ny[:, None], ny]


@lru_cache(maxsize=8)
def _parity_pairs(order):
    nx, ny = _axes(order)
    parity = (nx % 2) + 2 * (ny % 2)
    rows, cols = np.nonzero(parity[:, None] == parity)
    return rows, cols, (nx[rows], nx[cols]), (ny[rows], ny[cols])


def _shift_axis(xp, q_in, q_out, order, wavelength, offset, tilt):
    a, cs, ps = _beam(xp, q_in, wavelength)
    b, cd, pd = _beam(xp, q_out, wavelength)
    offset, tilt = xp.asarray(offset), xp.asarray(tilt)
    source_a = a**2 + 1j * cs
    z = source_a + b**2 - 1j * cd
    gaussian_b = 2 * source_a * offset + 2j * xp.pi / wavelength * xp.sin(tilt)
    central_shift = gaussian_b / (2 * z)
    linear = 2 * a * (central_shift - offset), 2 * b * central_shift
    seed = xp.sqrt(2 * a * b / z) * xp.exp(-source_a * offset**2 + z * central_shift**2)
    return _assemble_axis(xp, a, b, z, ps, pd, seed, order, linear)


def misaligned_coupling_matrix(
    q_in,
    q_out,
    *,
    order=0,
    wavelength=1.064e-6,
    offset_x=0.0,
    offset_y=0.0,
    tilt_x=0.0,
    tilt_y=0.0,
    q_y_in=None,
    q_y_out=None,
):
    """Project a transversely displaced, phase-ramped HG field at one plane.

    Offsets are source shifts in metres. The ramp is exp(+ik sin(tilt)*x),
    with tilt in radians. This models small-angle paraxial alignment, not
    exact rotation of the optical axis or a whole misaligned optical network.
    Returns the truncated operator indexed [target, source], as in coupling_matrix.
    """
    order = _order(order)
    xp = _xp(q_in, q_out, q_y_in, q_y_out, wavelength, offset_x, offset_y, tilt_x, tilt_y)
    wavelength = xp.asarray(wavelength, dtype=xp.float64)
    x = _shift_axis(xp, q_in, q_out, order, wavelength, offset_x, tilt_x)
    y = _shift_axis(
        xp,
        q_in if q_y_in is None else q_y_in,
        q_out if q_y_out is None else q_y_out,
        order,
        wavelength,
        offset_y,
        tilt_y,
    )
    nx, ny = _axes(order)
    return x[..., nx[:, None], nx] * y[..., ny[:, None], ny]
