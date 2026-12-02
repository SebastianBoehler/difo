import numpy as np
import pytest

from difo import spatial, spatial_cavity


def prepare(radii=(2.5, 2.5), **kwargs):
    return spatial_cavity.FabryPerot.prepare(1, *radii, r_in=0.99, t_in=0.01, r_end=0.99, t_end=0.01, **kwargs)


def test_matched_resonance_and_stability():
    c = prepare(order=5)
    assert c.q_x == pytest.approx(-0.5 + 1j)
    np.testing.assert_allclose(c.transmission(0), 1.0, atol=1e-13)
    np.testing.assert_allclose(c.circulating(0), 100.0, atol=1e-11)
    assert c.transmission(np.pi) < 3e-5
    with pytest.raises(ValueError, match="stable"):
        prepare(radii=(np.inf, np.inf))


def test_mode_power_and_exact_grouping():
    c = prepare(order=8, q_source=-0.46 + 1.21j)
    scan = np.linspace(-np.pi, np.pi, 137)
    modes = c.transmission(scan, per_mode=True)
    assert modes.shape == (len(scan), len(spatial.modes(8)))
    np.testing.assert_allclose(c.transmission(scan), modes.sum(axis=-1), atol=2e-14)
    assert len(c.scan_phase) <= 5
    assert np.max(modes[:, spatial.modes(8).index((2, 0))]) > 1e-3
    assert np.max(modes[:, spatial.modes(8).index((1, 0))]) == 0


def test_round_trip_operator_matches_iteration_and_broadcasts():
    a = np.array([[0.7, 0.12j], [0.2j, 0.4]])
    drive = np.array([1.0, 0.1j])
    phase = np.linspace(-1, 1, 5)
    measured = spatial_cavity.round_trip_solve(a, drive, phase)
    transfer = np.exp(1j * phase[:, None, None]) * a
    expected = np.zeros_like(measured)
    for _ in range(100):
        expected = drive + (transfer @ expected[..., None])[..., 0]
    np.testing.assert_allclose(measured, expected, atol=1e-13)


def test_jax_phase_gradient():
    jax = pytest.importorskip("jax")
    c = prepare(order=6, q_source=-0.46 + 1.21j)
    z, eps = 0.03, 1e-6
    reference = (c.transmission(z + eps) - c.transmission(z - eps)) / (2 * eps)
    np.testing.assert_allclose(jax.jit(jax.grad(c.transmission))(z), reference, rtol=2e-8)


@pytest.mark.parametrize("radii", [(2.5, 2.5), (1.8, 3.2), (0.65, 0.8), (np.inf, 2.5)])
def test_optional_finesse_full_cavity(radii):
    pytest.importorskip("finesse")
    from scripts.bench_hom_cavity import compare

    result = compare(4, 181, radii=radii, benchmark=False)
    assert result["max_abs_transmission_error"] < 3e-12
    assert result["max_abs_circulating_error"] < 3e-10
