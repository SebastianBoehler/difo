import numpy as np
import pytest


def test_lindblad_damping_matches_optical_loss_and_preserves_coherence():
    pytest.importorskip("scipy")
    from difo.fock_density import FockSpace
    from difo.open_system import evolve

    space = FockSpace(1, cutoff=3)
    ket = np.array([1, 0, 1j, 1]) / np.sqrt(3)
    rho = space.density(ket)
    annihilation = np.diag(np.sqrt(np.arange(1, 4)), 1)
    rate, time = 0.7, 0.39
    result = evolve(rho, np.zeros((4, 4)), [np.sqrt(rate) * annihilation], time)
    expected = space.loss(rho, 0, np.exp(-rate * time))
    np.testing.assert_allclose(result, expected, atol=1e-13)
    np.testing.assert_allclose(np.trace(result), 1, atol=1e-13)


def test_lindblad_coherent_rabi_evolution_and_limits():
    pytest.importorskip("scipy")
    from difo.open_system import evolve

    hamiltonian = np.array([[0, 1], [1, 0]])
    rho = np.diag([1, 0])
    time = 0.35
    result = evolve(rho, hamiltonian, [], time)
    target = np.array([np.cos(time), -1j * np.sin(time)])
    np.testing.assert_allclose(result, np.outer(target, target.conj()), atol=1e-13)
    with pytest.raises(ValueError, match="Hermitian"):
        evolve(rho, np.array([[0, 1], [0, 0]]), [], time)


def test_matrix_free_evolution_matches_complex_dense_generator():
    scipy = pytest.importorskip("scipy.linalg")
    from difo.open_system import Lindblad

    rng = np.random.default_rng(3)
    h, jump, state = rng.normal(size=(3, 3, 3)) + 1j * rng.normal(size=(3, 3, 3))
    rho = state @ state.conj().T
    rho /= np.trace(rho)
    plan = Lindblad.prepare(h + h.conj().T, [jump])
    expected = scipy.expm(0.6 * plan.generator) @ rho.ravel(order="F")
    np.testing.assert_allclose(plan.propagate(rho, 0.6).ravel(order="F"), expected, atol=1e-13)
    large = Lindblad.prepare(np.zeros((50, 50)))
    np.testing.assert_allclose(large.propagate(np.eye(50), 1.0), np.eye(50))
