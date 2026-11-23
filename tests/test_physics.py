"""The opt-in ``physics="finesse"`` build (``differometor_fast.physics``).

These tests need no Finesse: ``tests/data/finesse_reference.json`` holds Finesse 3.0.2's
values for a few setups (``python scripts/finesse_suite.py --record ...``; Finesse's own
matrices solved in extended precision).  ``tests/test_finesse.py`` runs Finesse itself.
"""

import copy
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import differometor_fast as dff
from differometor_fast import finesse_reference as FR
from differometor_fast import physics

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import finesse_suite  # noqa: E402

RECORDED = json.loads((Path(__file__).parent / "data" / "finesse_reference.json").read_text())["cases"]
SLOW = ("aligo", "voyager", "uifo")


def _build(setup, frequencies, mode, pairs=None):
    arrays, detectors, *_ = dff.run_build_step(
        copy.deepcopy(setup), [("f", "frequency")], np.asarray(frequencies), pairs, physics=mode
    )
    return arrays, detectors


def _relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _against_finesse(name, mode):
    record = RECORDED[name]
    setup = finesse_suite.cases()[name][0]()
    result = FR.evaluate(
        setup, record["frequencies"], simulate=dff.simulate, arrays=_build(setup, record["frequencies"], mode)
    )
    return dict(
        detector_power=_relative(result["detector_power"], record["detector_power"]),
        detector_signal=_relative(np.abs(result["detector_signal"]), record["detector_signal"]),
        noise=_relative(result["noise"], record["noise"]),
    )


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.slow) if n.startswith(SLOW) else n for n in RECORDED]
)
def test_finesse_physics_reproduces_finesse(name):
    """Powers, demodulated signals and quantum noise equal Finesse's."""
    deviation = _against_finesse(name, "finesse")
    assert deviation["detector_power"] < 1e-10
    assert deviation["noise"] < 1e-9
    # a dark-port transfer function is a difference of large numbers: allow its conditioning
    assert deviation["detector_signal"] < (1e-7 if "laser" in name else 1e-9)


def test_upstream_misses_the_vacuum_at_an_open_port():
    """A ``nothing`` with an open port in front of the photodiode: the vacuum entering there is
    half of the shot noise, and upstream has none of it."""
    assert physics.open_ports(finesse_suite.open_nothing()) == [("out", "right")]
    upstream = _against_finesse("probe-open-nothing/strain", "upstream")
    assert 0.3 < upstream["noise"] < 0.7
    assert upstream["detector_power"] < 1e-10 and upstream["detector_signal"] < 1e-9


@pytest.mark.slow
def test_voyager_without_squeezer_needs_the_open_port():
    """Without the squeezer the dark port sees the vacuum of the isolator's open port:
    upstream's quantum noise is a few percent of Finesse's."""
    setup = finesse_suite.voyager_without_squeezer()
    assert ("dbs2", "top") in physics.open_ports(setup)
    assert _against_finesse("probe-voyager-no-squeezer/strain", "upstream")["noise"] > 0.9


def test_upstream_reflects_wrongly_behind_a_tilted_beamsplitter():
    upstream = _against_finesse("probe-refractive/strain", "upstream")
    assert upstream["detector_power"] > 1e-2 and upstream["noise"] > 1e-2


@pytest.mark.slow
def test_sideband_frequency_matters_for_laser_noise_only():
    """aLIGO: the laser-amplitude transfer to the dark port moves by 3e-4 at 5 kHz; the strain
    transfer and the quantum noise do not move."""
    assert 1e-4 < _against_finesse("aligo/laser-amplitude", "upstream")["detector_signal"] < 1e-3
    strain = _against_finesse("aligo/strain", "upstream")
    assert strain["detector_signal"] < 1e-8 and strain["noise"] < 1e-8


def test_default_build_is_upstream():
    setup = finesse_suite.fabry_perot()
    frequencies = np.geomspace(1, 1000, 5)
    default, _ = _build(setup, frequencies, None)
    upstream, _ = _build(setup, frequencies, "upstream")
    corrected, _ = _build(setup, frequencies, "finesse")
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), default, upstream))
    assert sorted(corrected) == sorted(upstream)
    assert np.shape(corrected["parameters"])[1] > np.shape(upstream["parameters"])[1]
    with pytest.raises(ValueError):
        dff.run_build_step(copy.deepcopy(setup), physics="exact")
    with pytest.raises(ValueError):
        dff.configure(physics="exact")


def test_configure_physics():
    setup = finesse_suite.open_nothing()
    frequencies = np.geomspace(1, 1000, 3)
    try:
        dff.configure(physics="finesse")
        configured, _ = _build(setup, frequencies, None)
        _, _, noise = dff.run(copy.deepcopy(setup), [("f", "frequency")], frequencies)[:3]
    finally:
        dff.configure(physics="upstream")
    explicit, _ = _build(setup, frequencies, "finesse")
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), configured, explicit))
    upstream_noise = dff.run(copy.deepcopy(setup), [("f", "frequency")], frequencies)[2]
    assert np.all(np.asarray(noise) > 1.3 * np.asarray(upstream_noise))


def test_differences_report():
    report = physics.differences(finesse_suite.refractive())
    assert report["open_ports"] == []
    assert report["lower_sideband_surfaces"] == 6  # 4 surfaces + the 2 copies of the beamsplitter's back
    assert report["lower_sideband_optomechanical_couplings"] == 8


@pytest.mark.parametrize("case", ["recycled", "refractive"])
def test_every_engine_solves_the_corrected_arrays(case):
    """Upstream's ``simulate``, the host route, and the JAX engine under jit, grad and vmap."""
    from differometor.simulate import simulate as upstream

    setup = finesse_suite.recycled_michelson() if case == "recycled" else finesse_suite.refractive()
    pairs = [("mx", "reflectivity"), ("my", "tuning"), ("bs_mx", "length"), ("mxsus", "mass"), ("l0", "power")]
    arrays, _ = _build(setup, np.geomspace(2, 3000, 12), "finesse", pairs)
    x0 = jnp.asarray(dff.initial_parameters(arrays))
    static = {k: v for k, v in arrays.items() if k != "optimized_parameters"}
    reference = upstream(optimized_parameters=x0, **static)
    host = dff.simulate(optimized_parameters=np.asarray(x0), **static)
    jitted = jax.jit(lambda x: dff.simulate(optimized_parameters=x, **static))(x0)
    batched = jax.jit(jax.vmap(lambda x: dff.simulate(optimized_parameters=x, **static)))(jnp.stack([x0, x0]))
    for result in (host, jitted, tuple(v[0] for v in batched)):
        for ours, theirs in zip(result, reference):
            scale = np.max(np.abs(np.asarray(theirs)), axis=0)
            assert np.max(np.abs(np.asarray(ours) - np.asarray(theirs)) / scale) < 1e-9

    def loss(simulate):
        def f(x):
            carrier, signal, noise = simulate(optimized_parameters=x, **static)
            return jnp.sum(jnp.log(noise)) + jnp.sum(jnp.log(jnp.abs(signal[: carrier.shape[0]]).sum(0)))

        return jax.jit(jax.value_and_grad(f))

    (value, gradient), (value_ref, gradient_ref) = loss(dff.simulate)(x0), loss(upstream)(x0)
    assert abs(value - value_ref) < 1e-9 * abs(value_ref)
    assert np.linalg.norm(gradient - gradient_ref) < 1e-7 * np.linalg.norm(gradient_ref)


def test_swept_carrier_parameter_keeps_working():
    """A carrier sweep (no swept signal frequency): the corrections ride on the fixed f."""
    setup = finesse_suite.fabry_perot()
    tunings = np.linspace(0.1, 1.0, 4)
    built = {}
    for mode in ("upstream", "finesse"):
        arrays, *_ = dff.run_build_step(copy.deepcopy(setup), [("m2", "tuning")], tunings, physics=mode)
        built[mode] = [np.asarray(v) for v in dff.simulate(**arrays)]
    assert built["finesse"][0].shape == built["upstream"][0].shape
    np.testing.assert_allclose(built["finesse"][0], built["upstream"][0], rtol=1e-12)  # the carrier does not change
    np.testing.assert_allclose(built["finesse"][2], built["upstream"][2], rtol=1e-6)
