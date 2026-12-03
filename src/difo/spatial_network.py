"""Experimental directed optical port networks with diagonal scalar mode transfer."""

from dataclasses import dataclass

import numpy as np


def _vector(value):
    vec = np.atleast_1d(np.asarray(value, dtype=np.complex128))
    if vec.ndim != 1 or not vec.size or not np.isfinite(vec).all():
        raise ValueError("expected a nonempty finite scalar or one-dimensional mode vector")
    return vec


@dataclass(frozen=True)
class _PhaseScan:
    static: np.ndarray
    driven_response: np.ndarray
    feedback: np.ndarray

    def __call__(self, phase):
        phase = np.asarray(phase, dtype=float)
        if not np.isfinite(phase).all():
            raise ValueError("phase must be finite")
        delta = np.expm1(1j * phase[..., None])
        den = 1 - delta * self.feedback
        if np.any(np.abs(den) <= 8 * np.finfo(float).eps * np.maximum(1, np.abs(delta * self.feedback))):
            raise np.linalg.LinAlgError("singular optical network at one or more scan points")
        return self.static + (delta / den)[..., None] * self.driven_response


class PortNetwork:
    """Solve linear steady-state fields on a directed graph, independently per mode.

    A link is (input port, output port, complex field gain). A source maps a
    port to a mode vector. Scalars broadcast across modes; supply an explicit
    vector such as [1, 0, ...] to launch HG00 only. Mode conversion and
    polarization are not included. Outputs are ordered (..., mode, port).
    """

    def __init__(self, links, sources):
        edges = {}
        for src, dst, gain in links:
            key = src, dst
            if key in edges:
                raise ValueError(f"duplicate edge {key}")
            edges[key] = _vector(gain)
        if not sources:
            raise ValueError("at least one source is required")
        sources = {port: _vector(value) for port, value in sources.items()}
        names = dict.fromkeys(sources)
        for src, dst in edges:
            names.setdefault(src)
            names.setdefault(dst)
        self.ports = tuple(names)
        self._indices = dict(zip(names, range(len(names))))
        n = len(names)
        widths = {len(a) for a in (*edges.values(), *sources.values())} - {1}
        if len(widths) > 1:
            raise ValueError("inconsistent mode vector lengths")
        m = widths.pop() if widths else 1
        self._matrix = np.broadcast_to(np.eye(n, dtype=complex), (m, n, n)).copy()
        self._drive = np.zeros((m, n), dtype=complex)
        self._edges = frozenset(edges)
        for (src, dst), gain in edges.items():
            self._matrix[:, self._indices[dst], self._indices[src]] -= gain
        for port, amp in sources.items():
            self._drive[:, self._indices[port]] = amp

    def _select(self, ports):
        return slice(None) if ports is None else [self._indices[p] for p in ports]

    def solve(self, ports=None):
        """Return the complex amplitudes with the original edge gains."""
        fields = np.linalg.solve(self._matrix, self._drive[..., None])[..., 0]
        return fields[:, self._select(ports)]

    def prepare_phase_scan(self, src, dst, ports=None):
        """Factor once, then scan an additional phase in radians on one edge.

        Per-mode rank-one updates are evaluated without constructing or
        factoring a new system matrix at each point. Other links stay fixed.
        """
        if (src, dst) not in self._edges:
            raise ValueError(f"no edge from {src!r} to {dst!r}")
        i, j = self._indices[src], self._indices[dst]
        rhs = np.zeros((*self._drive.shape, 2), dtype=complex)
        rhs[..., 0] = self._drive
        gain = -self._matrix[:, j, i].copy()
        if i == j:
            gain += 1
        rhs[:, j, 1] = gain
        solved = np.linalg.solve(self._matrix, rhs)
        field, response = solved[..., 0], solved[..., 1]
        keep = self._select(ports)
        return _PhaseScan(field[:, keep], field[:, i, None] * response[:, keep], response[:, i])


def _optic(r, t, phase):
    if not np.isfinite([r, t, phase]).all() or min(r, t) < 0 or r + t > 1:
        raise ValueError("power coefficients must be nonnegative and total at most one; phase must be finite")
    return np.sqrt(r) * np.exp(2j * phase), np.sqrt(r) * np.exp(-2j * phase), 1j * np.sqrt(t)


def mirror(name, *, r, t, phase=0):
    """Two-sided mirror links; positive microscopic tuning is in radians."""
    a, b, transmission = _optic(r, t, phase)
    return [
        (f"{name}.p{p}.i", f"{name}.p{q}.o", gain)
        for p, q, gain in ((1, 1, a), (2, 2, b), (1, 2, transmission), (2, 1, transmission))
    ]


def beamsplitter(name, *, r, t, phase=0, angle=np.pi / 4):
    """Four-port ideal beam splitter, in Finesse's port ordering."""
    a, b, transmission = _optic(r, t, phase * np.cos(angle))
    return [
        (f"{name}.p{p}.i", f"{name}.p{q}.o", gain)
        for p, q, gain in (
            (1, 2, a),
            (2, 1, a),
            (3, 4, b),
            (4, 3, b),
            (1, 3, transmission),
            (3, 1, transmission),
            (2, 4, transmission),
            (4, 2, transmission),
        )
    ]


def space(a, b, gain=1):
    """Reciprocal free-space links with a scalar or explicit per-mode gain."""
    return [(f"{a}.o", f"{b}.i", gain), (f"{b}.o", f"{a}.i", gain)]


def paraxial_space(a, b, length, *, q_x, order, q_y=None):
    """Trace a reciprocal free-space segment and attach modal Gouy phases.

    Supply the forward beam q at the first port; free-space propagation gives
    q + length. Both directions use the same phase in this matched reciprocal
    basis. The HG00 Gouy phase is factored out, as in the Finesse comparison.
    """
    from .spatial import modes

    if not np.isfinite(length) or length < 0:
        raise ValueError("length must be finite and nonnegative")
    q_x, q_y = complex(q_x), complex(q_x if q_y is None else q_y)
    if not np.isfinite([q_x, q_y]).all() or min(q_x.imag, q_y.imag) <= 0:
        raise ValueError("q must be finite and in the upper half-plane")

    def gouy(q):
        return np.arctan2(q.real + length, q.imag) - np.arctan2(q.real, q.imag)

    nx, ny = np.asarray(modes(order)).T
    return space(a, b, np.exp(1j * (nx * gouy(q_x) + ny * gouy(q_y))))
