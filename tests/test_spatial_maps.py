import numpy as np
import pytest

from difo import spatial, spatial_maps


def test_exact_constant_phase_and_finite_detector():
    x = np.linspace(-0.006, 0.006, 257)
    y = np.linspace(-0.007, 0.007, 137)
    q = 1j
    screen = np.full((len(y), len(x)), 0.7 * np.exp(0.3j))
    a = spatial_maps.project_screen(x, y, screen, q, order=4)
    np.testing.assert_allclose(a, np.eye(len(a)) * screen[0, 0], atol=2e-14)
    astigmatic = spatial_maps.project_screen(x, y, screen, q, order=4, q_y_in=2j)
    np.testing.assert_allclose(astigmatic, a, atol=2e-14)
    # An equal HG00/HG10 superposition at the waist creates a split-detector beat.
    detector = spatial_maps.detector_matrix(x, y, np.broadcast_to(np.sign(x), screen.shape), q, order=1)
    np.testing.assert_allclose(detector, detector.conj().T)
    np.testing.assert_allclose(detector[0, 1], np.sqrt(2 / np.pi), atol=0.005)
    a = np.array([1.0, 1.0, 0]) / np.sqrt(2)
    assert spatial_maps.detector_beat(a, a, detector).real == pytest.approx(detector[0, 1].real)


def test_scatter_optional_finesse():
    finesse = pytest.importorskip("finesse")
    from finesse.knm import Map

    x = np.linspace(-0.006, 0.006, 401)
    y = np.linspace(-0.007, 0.007, 403)
    xx, yy = np.meshgrid(x, y)
    opd = 5e-5 * xx + 2e-5 * yy
    amplitude = np.exp(-(xx**2 + 2 * yy**2) / 0.004**2)
    wave = 1.064e-6
    k = 2 * np.pi / wave
    m = Map(x, y, opd=opd, amplitude=amplitude)
    q = finesse.BeamParam(q=1j)
    ref = m.scatter_matrix(q, k, 1, list(spatial.modes(4)))
    s = spatial_maps.screen_from_opd(opd, amplitude, wavelength=wave)
    value = spatial_maps.project_screen(x, y, s, complex(q), order=4, wavelength=wave)
    np.testing.assert_allclose(value, np.asarray(ref.data), atol=2e-10)
