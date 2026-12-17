import numpy as np
import pytest

from difo.gaussian import GaussianState


def test_gaussian_passive_coherent_loss_and_measurements():
    state = GaussianState.vacuum(2).displace(0, 1 + 2j).passive(np.array([[1, 1j], [1j, 1]]) / np.sqrt(2))
    state = state.loss(1, 0.5)
    np.testing.assert_allclose(state.homodyne(1), [-2, 1])
    mean, cov = state.heterodyne(1)
    np.testing.assert_allclose(mean, [-2, 1])
    np.testing.assert_allclose(cov, 2 * np.eye(2))
    assert state.click_probability(1) == pytest.approx(1 - np.exp(-1.25))


def test_gaussian_squeezing_overlaps_fock_and_respects_uncertainty():
    from difo.fock_density import FockSpace

    r = 0.41
    state = GaussianState.vacuum(2)
    assert state.squeeze(0, r).homodyne(0)[1] == pytest.approx(np.exp(-2 * r))
    for other in (None, 1):
        squeezed = state.squeeze(0, r, 0.4, other_mode=other)
        vacuum = FockSpace(2, cutoff=6).prepare_squeezing(0, other).matrix(r, 0.4)[0, 0]
        assert squeezed.click_probability(0) == pytest.approx(1 - abs(vacuum) ** 2)
    with pytest.raises(ValueError, match="uncertainty"):
        GaussianState(np.zeros(2), np.eye(2) / 2)
    with pytest.raises(ValueError, match="unitary"):
        state.passive(np.ones((2, 2)))


def test_jax_squeezing_gradient():
    jax = pytest.importorskip("jax")
    vacuum = GaussianState.vacuum(1)
    derivative = jax.jit(jax.grad(lambda r: vacuum.squeeze(0, r).loss(0, 0.7).homodyne(0)[1]))
    assert derivative(0.3) == pytest.approx(-1.4 * np.exp(-0.6))
