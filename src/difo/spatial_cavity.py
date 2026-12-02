"""Two-mirror HG cavity scans and an explicit finite-basis round-trip solver.

Separate from difo's frequency-domain carrier/sideband/noise graph. Mirror
power coefficients are single-frequency scalars. No apertures, radiation
pressure, optical phase maps, or automatic Gaussian tracing in a general graph.
"""

from dataclasses import dataclass

import numpy as np

from . import spatial


def _eigenmode(length, radius_in, radius_end):
    # Radii are positive for concave surfaces facing the cavity.
    g1, g2 = 1 - length / radius_in, 1 - length / radius_end
    product = g1 * g2
    if g1 == g2 == 0:
        # Degenerate confocal limit approached with equal mirror radii.
        z1 = zr = length / 2
    elif 0 < product < 1:
        den = g1 + g2 - 2 * product
        if not den:
            raise ValueError("cavity beam parameter is degenerate")
        z1 = length * g2 * (1 - g1) / den
        zr = length * np.sqrt(product * (1 - product)) / abs(den)
    else:
        raise ValueError("cavity must have a stable eigenmode: 0 < g1*g2 < 1 or symmetric confocal")
    q = complex(-z1, zr)
    gouy = 2 * (np.arctan2((q + length).real, zr) - np.arctan2(q.real, zr))
    return q, gouy


def _coating(r, t):
    if not np.isfinite(r) or not np.isfinite(t) or r < 0 or t < 0 or r + t > 1:
        raise ValueError("mirror R and T must be nonnegative and sum to at most one")


def round_trip_solve(operator, drive, phase=0.0):
    """Solve (I - exp(i*phase)*operator) @ a = drive, with broadcasting.

    The caller supplies a finite modal operator including all amplitude losses
    and static phases. This does not trace a cavity or infer modal couplings.
    """
    xp = spatial._xp(operator, drive, phase)
    operator, drive, phase = map(xp.asarray, (operator, drive, phase))
    if operator.ndim < 2 or operator.shape[-2] != operator.shape[-1]:
        raise ValueError("operator must end in a square matrix")
    if not drive.ndim or drive.shape[-1] != operator.shape[-1]:
        raise ValueError("drive must provide one amplitude per mode")
    a = xp.eye(operator.shape[-1], dtype=operator.dtype) - xp.exp(1j * phase[..., None, None]) * operator
    return xp.linalg.solve(a, drive[..., None])[..., 0]


@dataclass(frozen=True)
class FabryPerot:
    """Prepared aligned, scalar, two-mirror optical cavity.

    A source is projected into the cavity eigenbasis once. Scans are analytic
    in the uncoupled eigenmodes; this class does not solve general HOM networks.
    phase is the round-trip fundamental detuning in radians; positive phase
    enters as exp(+i*phase), equivalent to +2*ETM.phi in Finesse's scan.
    """

    q_x: complex
    q_y: complex
    length: float
    order: int
    phase_per_mode: np.ndarray
    modal_power: np.ndarray
    scan_phase: np.ndarray
    scan_power: np.ndarray
    r: float
    t_in: float
    t_end: float

    @classmethod
    def prepare(
        cls,
        length,
        radius_in,
        radius_end,
        *,
        r_in,
        t_in,
        r_end,
        t_end,
        order=0,
        q_source=None,
        q_y_source=None,
        radius_y_in=None,
        radius_y_end=None,
    ):
        """Prepare transmissive mirrors, optional astigmatism, and an HG00 source."""
        if not np.isfinite(length) or length <= 0:
            raise ValueError("length must be positive and finite")
        radii = [radius_in, radius_end]
        if radius_y_in is not None:
            radii.append(radius_y_in)
        if radius_y_end is not None:
            radii.append(radius_y_end)
        if any(np.isnan(r) or not r for r in radii):
            raise ValueError("mirror radii must be nonzero (use infinity for plane)")
        order = spatial._order(order)
        _coating(r_in, t_in)
        _coating(r_end, t_end)
        r = float(np.sqrt(r_in * r_end))
        if r >= 1:
            raise ValueError("round trip must have nonzero loss or transmission")
        qx, gx = _eigenmode(length, radius_in, radius_end)
        if radius_y_in is None and radius_y_end is None:
            qy, gy = qx, gx
        else:
            qy, gy = _eigenmode(
                length,
                radius_y_in if radius_y_in is not None else radius_in,
                radius_y_end if radius_y_end is not None else radius_end,
            )
        srcx = qx if q_source is None else q_source
        srcy = (qy if q_source is None else srcx) if q_y_source is None else q_y_source
        nx, ny = spatial._axes(order)
        kx = spatial._overlap_axis(np, srcx, qx, order)[:, 0]
        ky = kx if srcy == srcx and qy == qx else spatial._overlap_axis(np, srcy, qy, order)[:, 0]
        modal_power = np.abs(kx[nx] * ky[ny]) ** 2
        phase_per_mode = gx * (nx + ny) if gx == gy else gx * nx + gy * ny
        # Coalesce degenerate Gouy phases and discard exactly empty excitation.
        # This reduces circular-cavity scans from a triangular grid to O(order).
        keys, inv = np.unique(phase_per_mode, return_inverse=True)
        weights = np.bincount(inv, weights=modal_power)
        active = weights != 0
        scan_phase, scan_power = keys[active], weights[active]
        for array in (phase_per_mode, modal_power, scan_phase, scan_power):
            array.setflags(write=False)
        return cls(qx, qy, length, order, phase_per_mode, modal_power, scan_phase, scan_power, r, t_in, t_end)

    def circulating(self, phase, *, per_mode=False):
        """Circulating power for 1 W input; optionally retain the last mode axis."""
        xp = spatial._xp(phase)
        shift, weight = (self.phase_per_mode, self.modal_power) if per_mode else (self.scan_phase, self.scan_power)
        # Stable near resonance for high-finesse cavities.
        arg = (xp.asarray(phase, dtype=xp.float64)[..., None] + xp.asarray(shift)) * 0.5
        den = (1 - self.r) ** 2 + 4 * self.r * xp.sin(arg) ** 2
        power = self.t_in * xp.asarray(weight) / den
        return power if per_mode else xp.sum(power, axis=-1)

    def transmission(self, phase, *, per_mode=False):
        """Transmitted power for 1 W input and an ideal full-area photodiode."""
        return self.t_end * self.circulating(phase, per_mode=per_mode)
