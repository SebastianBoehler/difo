"""Small finite-dimensional, time-independent Lindblad master equations."""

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
    """A prepared constant Lindblad generator; numerical evaluation requires SciPy."""

    dimension: int
    generator: np.ndarray

    @classmethod
    def prepare(cls, hamiltonian, collapse=()):
        """Build the generator; each collapse operator includes its square-root rate."""
        h = _matrix(hamiltonian)
        n = len(h)
        if n > 24:
            raise ValueError("the dense Lindblad generator supports dimension at most 24")
        if not np.allclose(h, h.conj().T, atol=1e-12, rtol=0):
            raise ValueError("Hamiltonian must be Hermitian")
        eye = np.eye(n)
        # Column-major vec convention: vec(A @ rho @ B) = (B.T ⊗ A) @ vec(rho).
        generator = -1j * (np.kron(eye, h) - np.kron(h.T, eye))
        for value in collapse:
            jump = _matrix(value, n)
            rate = jump.conj().T @ jump
            generator += np.kron(jump.conj(), jump) - 0.5 * (np.kron(eye, rate) + np.kron(rate.T, eye))
        generator.setflags(write=False)
        return cls(n, generator)

    def propagate(self, density, time):
        """Apply the matrix exponential to a density operator without forming that exponential."""
        rho = _matrix(density, self.dimension)
        time = float(time)
        if not np.isfinite(time) or time < 0:
            raise ValueError("propagation time must be finite and nonnegative")
        if time == 0:
            return rho.copy()
        try:
            from scipy.sparse.linalg import expm_multiply
        except ModuleNotFoundError as e:
            if e.name != "scipy":
                raise
            raise ModuleNotFoundError("Lindblad evolution requires the optional difo[quantum] extra") from e
        vector = expm_multiply(time * self.generator, rho.ravel(order="F"))
        return vector.reshape(rho.shape, order="F")


def evolve(density, hamiltonian, collapse, time):
    """Solve a constant Lindblad equation once; reuse a Lindblad plan for repeated calls."""
    return Lindblad.prepare(hamiltonian, collapse).propagate(density, time)
