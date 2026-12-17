import numpy as np
import pytest

from difo import noise, rf
from difo.spatial_network import PortNetwork


def test_modulation_and_pdh_against_time_domain():
    pytest.importorskip("scipy")
    phase, depth, order = 0.32, 0.44, 10
    network = PortNetwork(
        [("in", "out", rf.phase_modulator(depth, order, phase=phase))], {"in": np.eye(2 * order + 1)[order]}
    )
    field = network.solve(["out"])[:, 0]
    times = np.arange(256) * (2 * np.pi / 256)
    waves = np.exp(1j * np.outer(times, np.arange(-order, order + 1)))
    np.testing.assert_allclose(waves @ field, np.exp(1j * depth * np.cos(times + phase)), atol=1e-13, rtol=0)
    assert abs(rf.demodulate(field)) < 1e-14
    filtered = field * np.linspace(0.1, 1, field.size)
    beat = np.mean(np.abs(waves @ filtered) ** 2 * 2 * np.exp(-1j * times))
    np.testing.assert_allclose(rf.demodulate(filtered), beat, atol=1e-14)
    sweep = rf.pdh_reflection(field, np.array([-0.01, 0, 0.01]), 0.25, r_in=0.9, r_end=0.99)
    assert abs(sweep[1]) < 1e-14 and abs(sweep[0]) > 1e-3
    np.testing.assert_allclose(sweep[0], -sweep[2], atol=1e-14)


def test_correlated_sources_through_feedback():
    edges = [("a", "b", 0.5j), ("b", "a", 0.4)]
    net = PortNetwork(edges, {"a": 1.0})
    transfer = net.noise_transfer({"b": 1.0}, {"one": {"a": 1.0}, "two": {"b": 1.0}})
    h = 1 / (1 - 0.2j)
    assert transfer["one"] == pytest.approx(0.5j * h)
    assert transfer["two"] == pytest.approx(h)
    psd = {"one": np.array([4.0, 0]), "two": 1.0}
    parts, total = noise.budget(transfer, psd, cross={("one", "two"): np.array([2j, 0])})
    np.testing.assert_allclose(total, [0.0, abs(h) ** 2], atol=1e-14)
    np.testing.assert_allclose(parts["one"], [abs(h) ** 2, 0.0])
    with pytest.raises(ValueError, match="positive semidefinite"):
        noise.budget(transfer, psd, cross={("two", "one"): 1.0})
