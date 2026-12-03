import numpy as np
import pytest


def test_vacuum_column_and_cutoff_match_infinite_space_formulas():
    from difo.fock import squeezed_vacuum
    from difo.fock_density import FockSpace

    for n_modes, partner in ((1, None), (2, 1)):
        space = FockSpace(n_modes, cutoff=8)
        plan = space.prepare_squeezing(0, partner)
        r, phi = 0.53, 0.67
        operator = plan.matrix(r, phi)
        occ, coeff = squeezed_vacuum(r, phi, pairs=4, two_mode=(n_modes == 2))
        lookup = dict(zip(space.occupations, range(len(space.occupations))))
        expected = np.zeros(len(space.occupations), complex)
        expected[[lookup[p] for p in occ]] = coeff
        np.testing.assert_allclose(operator[:, 0], expected, atol=1e-14)
        np.testing.assert_allclose(plan.matrix(0), np.eye(len(space.occupations)))
        retained = np.vdot(expected, expected).real
        assert retained < 1
        rho = space.squeeze(space.density(np.eye(len(expected))[0]), 0, r, phi, other_mode=partner)
        np.testing.assert_allclose(np.trace(rho).real, retained)


def test_nonvacuum_single_mode_matches_large_space_exponential():
    scipy = pytest.importorskip("scipy.linalg")
    from difo.fock_density import FockSpace

    cutoff = 8
    phase, strength = -0.8, 0.35
    a = np.diag(np.sqrt(np.arange(1, 64)), 1)
    a2 = a @ a
    z = np.exp(1j * phase)
    reference = scipy.expm(strength / 2 * (z.conjugate() * a2 - z * a2.T))
    s = FockSpace(1, cutoff=cutoff).prepare_squeezing(0).matrix(strength, phase)
    np.testing.assert_allclose(s[:, :6], reference[: cutoff + 1, :6], atol=2e-13)
    np.testing.assert_allclose(s.conj().T, FockSpace(1, cutoff=cutoff).prepare_squeezing(0).matrix(-strength, phase))


def test_two_mode_squeeze_after_passive_transform_and_count():
    from difo.fock_density import FockSpace

    space = FockSpace(2, cutoff=6)
    lookup = dict(zip(space.occupations, range(len(space.occupations))))
    ket = np.zeros(len(space.occupations))
    ket[lookup[(1, 0)]] = 1
    rho = space.density(ket)
    u = np.eye(2)[::-1]
    result = space.squeeze(space.passive(rho, u), 0, 0.42, other_mode=1)
    heralded, p = space.project(result, {1: 2})
    assert p == pytest.approx(2 * np.tanh(0.42) ** 2 / np.cosh(0.42) ** 4)
    assert space.pnr(heralded, {0: 1}) == pytest.approx(1)


def test_jax_gate_gradient_is_finite_at_zero_and_matches_vacuum_formula():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from difo.fock_density import FockSpace

    space = FockSpace(2, cutoff=4)
    gate = space.prepare_squeezing(0, 1)
    i = space.occupations.index((1, 1))

    def amplitude(r):
        return jnp.real(gate.matrix(r)[i, 0])

    derivative = jax.jit(jax.grad(amplitude))
    np.testing.assert_allclose(derivative(0.0), -1.0, atol=1e-13)
    np.testing.assert_allclose(derivative(0.35), (2 * np.tanh(0.35) ** 2 - 1) / np.cosh(0.35), atol=1e-13)
    with pytest.raises(ValueError, match="distinct"):
        space.prepare_squeezing(0, 0)
