import numpy as np
import pytest


def test_loss_is_trace_preserving_and_carries_coherences_between_sectors():
    from difo.fock_density import FockSpace

    space = FockSpace(1, cutoff=3)
    ket = np.array([0, 1, 0, 1j]) / np.sqrt(2)
    eta = 0.63
    out = space.loss(space.density(ket), 0, eta)
    expected = np.zeros_like(out)
    for k in range(4):
        from math import comb

        retained = np.zeros(4, dtype=complex)
        for n in range(k, 4):
            retained[n - k] = ket[n] * np.sqrt(comb(n, k) * eta ** (n - k) * (1 - eta) ** k)
        expected += np.outer(retained, retained.conj())
    np.testing.assert_allclose(out, expected, atol=1e-14)
    assert np.trace(out) == pytest.approx(1)
    assert abs(out[0, 2]) > 0.1


def test_passive_loss_dephase_and_condition_compose():
    from difo.fock_density import FockSpace

    space = FockSpace(2, cutoff=2)
    ix = {p: i for i, p in enumerate(space.occupations)}
    ket = np.zeros(len(ix), dtype=complex)
    ket[ix[(1, 1)]] = 1
    splitter = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    rho = space.passive(space.density(ket), splitter)
    dephased = space.dephase(rho, [0.2, 0.0])
    np.testing.assert_allclose(dephased[ix[(2, 0)], ix[(0, 2)]], rho[ix[(2, 0)], ix[(0, 2)]] * np.exp(-0.4))
    lossy = space.loss(dephased, 0, 0.7)
    assert space.pnr(lossy, {0: 1}) == pytest.approx(0.21)
    projected, p = space.project(lossy, {0: 1})
    assert p == pytest.approx(0.21)
    assert space.pnr(projected, {0: 1, 1: 0}) == pytest.approx(1)
    np.testing.assert_allclose(np.trace(lossy), 1)


def test_generic_kraus_matches_independent_qubit_amplitude_damping():
    from difo.fock_density import FockSpace

    space = FockSpace(1, cutoff=1)
    density = np.eye(2) / 2
    k0 = np.diag([1, np.sqrt(0.8)])
    k1 = np.array([[0, np.sqrt(0.2)], [0, 0]])
    np.testing.assert_allclose(space.kraus(density, [k0, k1]), space.loss(density, 0, 0.8))
    with pytest.raises(ValueError, match="trace preserving"):
        space.kraus(density, [k0])
