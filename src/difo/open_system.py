"""Finite-dimensional, time-independent Lindblad master equations."""

from dataclasses import dataclass

import numpy as np


def _matrix(value, n=None):
    a = np.asarray(value, dtype=complex)
    if a.ndim != 2 or not a.shape[0] or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError("expected a nonempty finite square matrix")
    if n is not None and a.shape != (n, n):
        raise ValueError(f"expected a {n}-by-{n} matrix")
    return a


@dataclass(frozen=True)
class Lindblad:
    """Prepared constant generator acting directly on density matrices."""

    dimension: int
    _drift: np.ndarray
    _jumps: tuple
    _trace: float

    @classmethod
    def prepare(cls, hamiltonian, collapse=()):
        """Build the generator. Each collapse operator includes its square-root rate."""
        h = _matrix(hamiltonian)
        n = len(h)
        if not np.allclose(h, h.conj().T, atol=1e-12, rtol=0):
            raise ValueError("Hamiltonian must be Hermitian")
        drift = -1j * h
        jumps = []
        trace = 0.0
        for value in collapse:
            jump = _matrix(value, n).copy()
            adj = jump.conj().T
            drift -= 0.5 * (adj @ jump)
            trace += abs(np.trace(jump)) ** 2 - n * np.vdot(jump, jump).real
            jump.setflags(write=False)
            adj.setflags(write=False)
            jumps.append((jump, adj))
        drift.setflags(write=False)
        return cls(n, drift, tuple(jumps), trace)

    @property
    def generator(self):
        """Materialize the dense column-major generator only on explicit request."""
        eye = np.eye(self.dimension)
        matrix = np.kron(eye, self._drift) + np.kron(self._drift.conj(), eye)
        for jump, adj in self._jumps:
            matrix += np.kron(adj.T, jump)
        matrix.setflags(write=False)
        return matrix

    def propagate(self, density, time):
        """Apply the exponential with O(d²) storage per operator. Requires difo[quantum]."""
        rho = _matrix(density, self.dimension)
        time = float(time)
        if not np.isfinite(time) or time < 0:
            raise ValueError("propagation time must be finite and nonnegative")
        if time == 0:
            return rho.copy()
        try:
            from scipy.sparse.linalg import LinearOperator, expm_multiply
        except ModuleNotFoundError as e:
            if e.name != "scipy":
                raise
            raise ModuleNotFoundError("Lindblad evolution requires the optional difo[quantum] extra") from e
        drift, adjoint = self._drift, self._drift.conj().T

        def action(vector, reverse=False):
            x = vector.reshape(rho.shape, order="F")
            result = adjoint @ x + x @ drift if reverse else drift @ x + x @ adjoint
            for jump, adj in self._jumps:
                result += adj @ x @ jump if reverse else jump @ x @ adj
            return (time * result).ravel(order="F")

        op = LinearOperator((rho.size, rho.size), matvec=action, rmatvec=lambda v: action(v, True), dtype=complex)
        vector = expm_multiply(op, rho.ravel(order="F"), traceA=time * self._trace)
        return vector.reshape(rho.shape, order="F")


def evolve(density, hamiltonian, collapse, time):
    """Solve a constant Lindblad equation once. Reuse a Lindblad plan for repeated calls."""
    return Lindblad.prepare(hamiltonian, collapse).propagate(density, time)
