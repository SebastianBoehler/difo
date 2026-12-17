import numpy as np
import pytest

import difo
from difo.components import X_SCALE


def suspension(kind, **properties):
    s = difo.Setup()
    s.add("laser", "laser", power=1)
    s.add("mirror", "mirror", reflectivity=0.9)
    s.space("laser", "mirror", length=1.0)
    s.add(kind, "sus", target="mirror", mass=3, **properties)
    s.add("frequency", "f")
    s.add("signal", "drive", target="sus_force", amplitude=1e-9, phase=30)
    s.add("detector", "d", target="mirror", port="left", direction="out")
    return s


@pytest.mark.parametrize("kind", ["free_mass", "oscillator"])
def test_suspension_force_matches_analytic_response(kind):
    kwargs = {} if kind == "free_mass" else {"resonance": 5.0, "damping": 0.2}
    setup = suspension(kind, **kwargs)
    freq = np.array([2.0, 5.0, 7.0])
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], freq, [("sus", "mass")])
    arrays.pop("optimized_parameters")
    _, signal, _ = difo.simulate(np.array([3.0]), **arrays)
    force, displacement, drive = np.asarray(signal)[-3:]
    omega = 2 * np.pi * freq
    stiffness = (2 * np.pi * kwargs.get("resonance", 0)) ** 2 - omega**2 + 1j * omega * kwargs.get("damping", 0)
    np.testing.assert_allclose(drive, 1e-9 * np.exp(1j * np.pi / 6), atol=1e-22, rtol=1e-13)
    np.testing.assert_allclose(force * X_SCALE, drive, rtol=1e-10)
    np.testing.assert_allclose(displacement, force / (3 * stiffness), rtol=1e-13)
    assert np.max(np.abs(signal[:-3])) > 0


def test_unphysical_oscillator_rejected():
    with pytest.raises(ValueError, match="damping"):
        suspension("oscillator", damping=-1)
