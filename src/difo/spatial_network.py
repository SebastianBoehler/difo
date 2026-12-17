"""Experimental directed optical port networks with scalar mode transfer."""

from dataclasses import dataclass

import numpy as np

from . import _modal_solve
from .spatial import _xp


def _vector(value, *, matrix=False):
    xp = _xp(value)
    vec = xp.atleast_1d(xp.asarray(value, dtype=xp.complex128))
    if (
        not vec.size
        or (xp is np and not np.isfinite(vec).all())
        or not (vec.ndim == 1 or (matrix and vec.ndim == 2 and vec.shape[0] == vec.shape[1]))
    ):
        label = " or square mode matrix" if matrix else ""
        raise ValueError(f"expected a finite scalar or mode vector{label}")
    return vec.copy() if xp is np else vec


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


@dataclass(frozen=True)
class _BlockPhaseScan:
    static: np.ndarray
    src_field: np.ndarray
    response: np.ndarray
    feedback: np.ndarray

    def __call__(self, phase):
        phase = np.asarray(phase, dtype=float)
        if not np.isfinite(phase).all():
            raise ValueError("phase must be finite")
        flat = phase.ravel()
        out = np.empty((len(flat), *self.static.shape), dtype=complex)
        eye = np.eye(len(self.src_field), dtype=complex)
        # Bound temporary matrix storage independently of the sweep length.
        chunk = max(1, (4 * 1024**2) // eye.nbytes)
        for start in range(0, len(flat), chunk):
            sl = slice(start, start + chunk)
            delta = np.expm1(1j * flat[sl, None, None])
            low_rank = eye - delta * self.feedback
            gain = np.linalg.solve(low_rank, delta * self.src_field[:, None])[..., 0]
            update = gain @ self.response
            out[sl] = self.static + update.reshape(-1, *self.static.shape)
        return out.reshape(*phase.shape, *self.static.shape)


class PortNetwork:
    """Solve linear steady-state fields on a directed graph.

    A link is (input port, output port, complex field gain). A source maps a
    port to a mode vector. Scalars broadcast across modes; supply an explicit
    vector such as [1, 0, ...] to launch HG00 only. A square transfer matrix
    maps the source mode vector into the destination basis. Diagonal gains use
    the fast independent-mode path. Outputs are ordered (..., mode, port).
    """

    def __init__(self, links, sources):
        edges = {}
        for src, dst, gain in links:
            key = src, dst
            if key in edges:
                raise ValueError(f"duplicate edge {key}")
            edges[key] = _vector(gain, matrix=True)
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
        widths = {len(a) for a in (*edges.values(), *sources.values()) if a.ndim == 2 or len(a) > 1}
        if len(widths) > 1:
            raise ValueError("inconsistent mode vector lengths")
        m = widths.pop() if widths else 1
        self._edges = edges
        self._xp = _xp(*edges.values(), *sources.values())
        self._coupled = any(g.ndim == 2 for g in edges.values())
        self._modes = m
        if self._coupled or self._xp is not np:
            xp = self._xp
            self._drive = xp.stack([xp.broadcast_to(sources.get(p, 0j), (m,)) for p in self.ports])
            return
        self._matrix = np.broadcast_to(np.eye(n, dtype=complex), (m, n, n)).copy()
        self._drive = np.zeros((m, n), dtype=complex)
        for (src, dst), gain in edges.items():
            self._matrix[:, self._indices[dst], self._indices[src]] -= gain
        for port, amp in sources.items():
            self._drive[:, self._indices[port]] = amp

    def _select(self, ports):
        return slice(None) if ports is None else [self._indices[p] for p in ports]

    def solve(self, ports=None):
        """Return the complex amplitudes with the original edge gains."""
        if self._coupled or self._xp is not np:
            fields = _modal_solve.solve(self._xp, self.ports, self._edges, self._drive[..., None])[..., 0].T
        else:
            fields = np.linalg.solve(self._matrix, self._drive[..., None])[..., 0]
        return fields[:, self._select(ports)]

    def noise_transfer(self, readout, sources):
        """Map named unit drives to a scalar field readout with one adjoint solve.

        readout maps ports to mode weights (weight^H field). Each named
        source is a mapping of ports to their complex mode drive vectors.
        """
        if not readout or not sources:
            raise ValueError("expected readout weights and at least one source")
        xp = _xp(self._drive, *readout.values(), *(v for source in sources.values() for v in source.values()))

        def vectors(mapping):
            if not mapping or not mapping.keys() <= self._indices.keys():
                raise ValueError("expected a nonempty mapping of known optical ports")
            return xp.stack([xp.broadcast_to(mapping.get(p, 0j), (self._modes,)) for p in self.ports])

        adjoint = {(dst, src): gain.conj().T for (src, dst), gain in self._edges.items()}
        weights = _modal_solve.solve(xp, self.ports, adjoint, vectors(readout)[..., None])[..., 0]
        return {name: xp.vdot(weights, vectors(drive)) for name, drive in sources.items()}

    def prepare_phase_scan(self, src, dst, ports=None):
        """Factor once, then scan an additional phase in radians on one edge.

        Uses a rank-one update per independent mode, or a mode-sized block
        update for coupled networks, without refactoring the full graph.
        """
        if (src, dst) not in self._edges:
            raise ValueError(f"no edge from {src!r} to {dst!r}")
        keep = self._select(ports)
        if self._xp is not np:
            raise ValueError("prepared phase scans require NumPy inputs")
        if self._coupled:
            m = self._modes
            i, j = self._indices[src], self._indices[dst]
            rhs = np.zeros((len(self.ports), m, 1 + m), dtype=complex)
            rhs[:, :, 0] = self._drive
            gain = self._edges[src, dst]
            rhs[j, :, 1:] = gain if gain.ndim == 2 else np.eye(m) * gain
            solved = _modal_solve.solve(np, self.ports, self._edges, rhs)
            fields = solved[:, :, 0].T[:, keep]
            response = solved[:, :, 1:].transpose(2, 1, 0)[..., keep]
            return _BlockPhaseScan(fields, solved[i, :, 0], response.reshape(m, -1), solved[i, :, 1:])

        i, j = self._indices[src], self._indices[dst]
        rhs = np.zeros((*self._drive.shape, 2), dtype=complex)
        rhs[..., 0] = self._drive
        gain = -self._matrix[:, j, i].copy()
        if i == j:
            gain += 1
        rhs[:, j, 1] = gain
        solved = np.linalg.solve(self._matrix, rhs)
        field, response = solved[..., 0], solved[..., 1]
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
