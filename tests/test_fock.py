import numpy as np
import pytest


def test_identical_and_partially_distinguishable_photons():
    from difo.fock import FockPlan, group_counts

    # Mode order: two orthogonal internal modes per output port.
    # The second photon has squared overlap 0.36 with the first.
    splitter = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    u = np.kron(splitter, np.eye(2))
    plan = FockPlan.prepare([(1, 0, 1, 0), (1, 0, 0, 1)])
    for visibility in (0.0, 0.36, 1.0):
        ket = plan.evolve(u, [np.sqrt(visibility), np.sqrt(1 - visibility)])
        bins = group_counts(plan.occupations, ket, ((0, 1), (2, 3)))
        assert bins[(1, 1)] == pytest.approx((1 - visibility) / 2, abs=1e-14)
        assert bins[(2, 0)] == pytest.approx((1 + visibility) / 4, abs=1e-14)
        assert sum(bins.values()) == pytest.approx(1.0)


def test_two_photon_loss_matches_binomial_and_heralding_is_coherent():
    from difo.fock import FockPlan, condition, group_counts, vacuum_loss

    plan = FockPlan.prepare([(2,)], output_modes=2)
    ket = plan.evolve(vacuum_loss(np.eye(1), [0.7]))
    bins = group_counts(plan.occupations, ket, ((0,),))
    assert bins == pytest.approx({(0,): 0.09, (1,): 0.42, (2,): 0.49})
    occ, selected, p = condition(plan.occupations, ket, {1: 1})
    assert occ == ((1,),)
    np.testing.assert_allclose(abs(selected), 1)
    assert p == pytest.approx(0.42)


def test_dephasing_preserves_population_and_correctly_damps_noon_coherence():
    from difo.fock import phase_diffusion

    rho = np.full((2, 2), 0.5)
    result = phase_diffusion([(2, 0), (0, 2)], rho, [0.25, 0.0])
    np.testing.assert_allclose(np.diag(result), 0.5)
    np.testing.assert_allclose(result[0, 1], 0.5 * np.exp(-0.5))


def test_jax_passive_gradient_matches_analytic_probability():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from difo.fock import FockPlan

    plan = FockPlan.prepare([(1, 1)])
    coin = plan.occupations.index((1, 1))

    def power(theta):
        s, c = jnp.sin(theta), jnp.cos(theta)
        u = jnp.array([[c, -s], [s, c]])
        return jnp.abs(plan.evolve(u)[coin]) ** 2

    theta = 0.3
    np.testing.assert_allclose(jax.jit(jax.grad(power))(theta), -2 * np.sin(4 * theta), atol=1e-12)


def test_squeezed_vacuum_sources_report_truncated_weights():
    from difo.fock import squeezed_vacuum

    r, phase = 0.4, 0.2
    occupations, coefficients = squeezed_vacuum(r, phase, pairs=4, two_mode=True)
    assert occupations == tuple((n, n) for n in range(5))
    np.testing.assert_allclose(coefficients[1:] / coefficients[:-1], -np.exp(1j * phase) * np.tanh(r))
    np.testing.assert_allclose(np.vdot(coefficients, coefficients), 1 - np.tanh(r) ** 10)
    occupations, coefficients = squeezed_vacuum(r, phase, pairs=4)
    assert occupations == tuple((2 * n,) for n in range(5))
    np.testing.assert_allclose(coefficients[1] / coefficients[0], -np.exp(1j * phase) * np.tanh(r) / np.sqrt(2))


def test_fixed_sector_agrees_with_independent_three_photon_permanents():
    from itertools import permutations
    from math import factorial, prod

    from difo.fock import FockPlan

    rng = np.random.default_rng(774)
    u, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    occupations = [(2, 1, 0, 0), (0, 0, 1, 2)]
    coeff = np.array([1, 1j]) / np.sqrt(2)
    plan = FockPlan.prepare(occupations)
    expected = []
    for output in plan.occupations:
        result = 0j
        for amplitude, initial in zip(coeff, occupations):
            columns = np.repeat(np.arange(4), initial)
            rows = np.repeat(np.arange(4), output)
            matrix = u[np.ix_(rows, columns)]
            permanent = sum(prod(matrix[i, j] for i, j in enumerate(p)) for p in permutations(range(3)))
            normalizer = np.sqrt(prod(factorial(i) for i in (*output, *initial)))
            result += amplitude * permanent / normalizer
        expected.append(result)
    np.testing.assert_allclose(plan.evolve(u, coeff), expected, atol=1e-14)
    np.testing.assert_allclose(sum(abs(plan.evolve(u, coeff)) ** 2), 1, atol=1e-14)


def test_coherent_source_preserves_poisson_cutoff_weight():
    from difo.fock import coherent_state

    alpha = 0.9 - 0.4j
    occ, ket = coherent_state(alpha, cutoff=5)
    assert occ == tuple((n,) for n in range(6))
    np.testing.assert_allclose(ket[1:] / ket[:-1], alpha / np.sqrt(np.arange(1, 6)))
    np.testing.assert_allclose(abs(ket[0]) ** 2, np.exp(-(abs(alpha) ** 2)))
    assert np.vdot(ket, ket).real < 1
