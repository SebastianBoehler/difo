"""The model (``differometor_fast.physics``): Finesse 3's.

These tests need no Finesse: ``tests/data/finesse_reference.json`` holds Finesse 3.0.2's
values for a few setups (``python scripts/finesse_suite.py --record ...``; Finesse's own
matrices solved in extended precision).  ``tests/test_finesse.py`` runs Finesse itself.
The tests that show what differometor 0.0.5's model misses build it through the private
``_testing.legacy_model`` hook, or with the differometor package.
"""

import copy
import inspect
import json
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import differometor_fast as dff
from differometor_fast import _testing, dropin, physics
from differometor_fast import finesse_reference as FR

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import finesse_suite  # noqa: E402

RECORDED = json.loads((Path(__file__).parent / "data" / "finesse_reference.json").read_text())["cases"]
SLOW = ("aligo", "voyager", "uifo")
DENSE = dropin.REFERENCE_SIMULATE  # one LAPACK solve per system, the same component functions


def _build(setup, frequencies, pairs=None, legacy=False):
    with _testing.legacy_model() if legacy else warnings.catch_warnings():
        arrays, detectors, *_ = dff.run_build_step(
            copy.deepcopy(setup), [("f", "frequency")], np.asarray(frequencies), pairs
        )
    return arrays, detectors


def _relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _against_finesse(name, legacy=False, package=None):
    record = RECORDED[name]
    setup = finesse_suite.cases()[name][0]()
    arrays = None if package else _build(setup, record["frequencies"], legacy=legacy)
    result = FR.evaluate(setup, record["frequencies"], arrays=arrays, package=package)
    return dict(
        detector_power=_relative(result["detector_power"], record["detector_power"]),
        detector_signal=_relative(np.abs(result["detector_signal"]), record["detector_signal"]),
        noise=_relative(result["noise"], record["noise"]),
    )


def _static(arrays):
    return {k: v for k, v in arrays.items() if k != "optimized_parameters"}


def _worst(result, reference):
    return max(
        float(np.max(np.abs(np.ravel(ours) - np.ravel(theirs))) / np.max(np.abs(np.asarray(theirs))))
        for ours, theirs in zip(result, reference)
    )


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.slow) if n.startswith(SLOW) else n for n in RECORDED]
)
def test_builds_reproduce_finesse(name):
    """Powers, demodulated signals and quantum noise equal Finesse's."""
    deviation = _against_finesse(name)
    assert deviation["detector_power"] < 1e-10
    assert deviation["noise"] < 1e-9
    # a dark-port transfer function is a difference of large numbers: allow its conditioning
    assert deviation["detector_signal"] < (1e-7 if "laser" in name else 1e-9)


def test_there_is_one_model_and_no_option_for_it():
    for function in (dff.run_build_step, dff.configure, dff.make_uifo_problem, dff.run, dff.run_setups):
        assert "physics" not in inspect.signature(function).parameters
    assert inspect.signature(dff.make_uifo_problem).parameters["fast_build"].default is True
    setup = finesse_suite.fabry_perot()
    with pytest.raises(TypeError):
        dff.run_build_step(copy.deepcopy(setup), physics="finesse")
    with pytest.raises(TypeError):
        dff.configure(physics="finesse")
    frequencies = np.geomspace(1, 1000, 5)
    (built, _), (legacy, _) = _build(setup, frequencies), _build(setup, frequencies, legacy=True)
    assert sorted(built) == sorted(legacy)
    assert np.shape(built["parameters"])[1] > np.shape(legacy["parameters"])[1]  # the multiples of f


def test_legacy_hook_builds_the_differometor_packages_arrays():
    """The private hook is the oracle of the regression tests: differometor 0.0.5's arrays."""
    differometor = pytest.importorskip("differometor.build")
    del differometor
    reference = sys.modules["differometor.simulate"].run_build_step
    setup, frequencies = finesse_suite.recycled_michelson(), np.geomspace(1, 1000, 5)
    theirs, *_ = reference(copy.deepcopy(setup), [("f", "frequency")], jnp.asarray(frequencies)[None])
    ours, _ = _build(setup, frequencies[None], legacy=True)
    for key, value in theirs.items():
        if key != "linking_function_indices":  # the registry grows with every build
            assert jax.tree.all(
                jax.tree.map(lambda a, b: bool(np.allclose(a, b, rtol=4e-16, atol=0)), ours[key], value)
            )


def test_differometors_model_misses_the_vacuum_at_an_open_port():
    """A ``nothing`` with an open port in front of the photodiode: the vacuum entering there is
    half of the shot noise, and differometor's builder leaves it out."""
    assert physics.open_ports(finesse_suite.open_nothing()) == [("out", "right")]
    legacy = _against_finesse("probe-open-nothing/strain", legacy=True)
    assert 0.3 < legacy["noise"] < 0.7
    assert legacy["detector_power"] < 1e-10 and legacy["detector_signal"] < 1e-9


@pytest.mark.slow
def test_voyager_without_squeezer_needs_the_open_port():
    """Without the squeezer the dark port sees the vacuum of the isolator's open port:
    without it the quantum noise is a few percent of Finesse's."""
    setup = finesse_suite.voyager_without_squeezer()
    assert ("dbs2", "top") in physics.open_ports(setup)
    assert _against_finesse("probe-voyager-no-squeezer/strain", legacy=True)["noise"] > 0.9


def test_differometor_reflects_wrongly_behind_a_tilted_beamsplitter():
    """The back surface between two refractive indices: corrected in the component function
    here, so only the differometor package itself shows the error."""
    pytest.importorskip("differometor")
    theirs = _against_finesse("probe-refractive/strain", package="differometor")
    assert theirs["detector_power"] > 1e-2 and theirs["noise"] > 1e-2


@pytest.mark.slow
def test_sideband_frequency_matters_for_laser_noise_only():
    """aLIGO: the laser-amplitude transfer to the dark port moves by 3e-4 at 5 kHz; the strain
    transfer and the quantum noise do not move."""
    assert 1e-4 < _against_finesse("aligo/laser-amplitude", legacy=True)["detector_signal"] < 1e-3
    strain = _against_finesse("aligo/strain", legacy=True)
    assert strain["detector_signal"] < 1e-8 and strain["noise"] < 1e-8


def test_differences_report():
    report = physics.differences(finesse_suite.refractive())
    assert report["open_ports"] == []
    assert report["lower_sideband_surfaces"] == 4
    assert report["lower_sideband_optomechanical_couplings"] == 8


@pytest.mark.parametrize("case", ["recycled", "refractive"])
def test_every_engine_solves_the_built_arrays(case):
    """The dense solver, the host route, and the JAX engine under jit, grad and vmap."""
    setup = finesse_suite.recycled_michelson() if case == "recycled" else finesse_suite.refractive()
    pairs = [("mx", "reflectivity"), ("my", "tuning"), ("bs_mx", "length"), ("mxsus", "mass"), ("l0", "power")]
    arrays, _ = _build(setup, np.geomspace(2, 3000, 12), pairs)
    x0 = jnp.asarray(dff.initial_parameters(arrays))
    static = _static(arrays)
    reference = DENSE(optimized_parameters=x0, **static)
    host = dff.simulate(optimized_parameters=np.asarray(x0), **static)
    jitted = jax.jit(lambda x: dff.simulate(optimized_parameters=x, **static))(x0)
    batched = jax.jit(jax.vmap(lambda x: dff.simulate(optimized_parameters=x, **static)))(jnp.stack([x0, x0]))
    for result in (host, jitted, tuple(v[0] for v in batched)):
        for ours, theirs in zip(result, reference):
            scale = np.max(np.abs(np.asarray(theirs)), axis=0)
            assert np.max(np.abs(np.asarray(ours) - np.asarray(theirs)) / scale) < 1e-9

    (value, gradient), (value_ref, gradient_ref) = _loss(dff.simulate, static)(x0), _loss(DENSE, static)(x0)
    assert abs(value - value_ref) < 1e-9 * abs(value_ref)
    assert np.linalg.norm(gradient - gradient_ref) < 1e-7 * np.linalg.norm(gradient_ref)


def _loss(simulate, static):
    def f(x):
        carrier, signal, noise = simulate(optimized_parameters=x, **static)
        return jnp.sum(jnp.log(noise)) + jnp.sum(jnp.log(jnp.abs(signal[: carrier.shape[0]]).sum(0)))

    return jax.jit(jax.value_and_grad(f))


@pytest.mark.parametrize("case", ["recycled", "refractive"])
def test_optimized_signal_frequency(case):
    """``("f", "frequency")`` among the optimization pairs (the stock pair lists have it): the
    multiples of f follow the optimized value through links, on every engine."""
    make = finesse_suite.recycled_michelson if case == "recycled" else finesse_suite.refractive
    pairs = [("mx", "reflectivity"), ("f", "frequency"), ("my", "tuning"), ("l0", "power")]
    others = [pair for pair in pairs if pair[0] != "f"]
    arrays, *_ = dff.run_build_step(make(), None, None, pairs)
    assert set(np.asarray(arrays["linked_indices"]).tolist()) == {
        int(np.asarray(arrays["optimized_parameter_indices"])[1])
    }
    static = _static(arrays)
    x0 = np.asarray(dff.initial_parameters(arrays)).copy()

    def with_constant(frequency):
        setup = make()
        setup.nodes["f"]["properties"]["frequency"] = frequency
        built, *_ = dff.run_build_step(setup, None, None, others)
        return _static(built)

    for frequency in (10.0, 333.0, 4000.0):
        x = x0.copy()
        x[1] = frequency
        rest = jnp.asarray(np.delete(x, 1))
        reference = DENSE(optimized_parameters=rest, **with_constant(frequency))
        swept, *_ = dff.run_build_step(make(), [("f", "frequency")], np.array([frequency]), others)
        results = dict(
            dense=DENSE(optimized_parameters=jnp.asarray(x), **static),
            host=dff.simulate(optimized_parameters=x, **static),
            jit=jax.jit(lambda x: dff.simulate(optimized_parameters=x, **static))(jnp.asarray(x)),
            vmap=tuple(
                v[1]
                for v in jax.jit(jax.vmap(lambda x: dff.simulate(optimized_parameters=x, **static)))(
                    jnp.stack([jnp.asarray(x0), jnp.asarray(x)])
                )
            ),
            swept=dff.simulate(optimized_parameters=np.asarray(rest), **_static(swept)),
        )
        for name, result in results.items():
            assert _worst(result, reference) < (1e-13 if name == "dense" else 1e-10), (name, frequency)

    x = x0.copy()
    x[1] = 333.0
    (value, gradient), (value_ref, gradient_ref) = (
        _loss(dff.simulate, static)(jnp.asarray(x)),
        _loss(DENSE, static)(jnp.asarray(x)),
    )
    assert abs(value - value_ref) < 1e-12 * abs(value_ref)
    assert np.linalg.norm(gradient - gradient_ref) < 1e-9 * np.linalg.norm(gradient_ref)

    def constant_loss(frequency):
        return float(_loss(dff.simulate, with_constant(frequency))(jnp.asarray(np.delete(x, 1)))[0])

    step = 1e-2
    finite_difference = (constant_loss(333.0 + step) - constant_loss(333.0 - step)) / (2 * step)
    assert abs(gradient[1].real - finite_difference) < 1e-5 * abs(finite_difference)
    # the host pullback
    outputs, pullback = dff.host.simulate_with_pullback(x, static)
    cotangent = pullback((np.zeros_like(outputs[0]), np.zeros_like(outputs[1]), 1 / np.atleast_1d(outputs[2])))
    wanted = jax.grad(lambda x: jnp.sum(jnp.log(dff.simulate(optimized_parameters=x, **static)[2])))(jnp.asarray(x))
    assert np.linalg.norm(cotangent - np.asarray(wanted)) < 1e-9 * np.linalg.norm(wanted)


@pytest.mark.parametrize("name", ["voyager", "aligo"])
def test_stock_pair_lists_build_the_same_model(name):
    """The pair lists of ``setups.voyager()`` / ``aligo()`` optimize everything: the signal
    frequency, the refractive indices, the beamsplitter angle.  At the setup's own values the
    result equals the build without pairs."""
    setup, pairs = getattr(dff.setups, name)()
    frequencies = np.geomspace(5, 5000, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        arrays, *_ = dff.run_build_step(copy.deepcopy(setup), [("f", "frequency")], frequencies, pairs)
        plain, *_ = dff.run_build_step(copy.deepcopy(setup), [("f", "frequency")], frequencies)
    x0 = dff.initial_parameters(arrays)
    reference = dff.simulate(**plain)
    jitted = jax.jit(lambda x: dff.simulate(x, **_static(arrays)))(jnp.asarray(x0))
    for result in (dff.simulate(x0, **_static(arrays)), jitted):
        carrier, signal, noise = (_worst([ours], [theirs]) for ours, theirs in zip(result, reference))
        # Voyager's signal solve amplifies the last bit of the carrier matrix, which the
        # optimized build recomputes, to 1e-9 (the same with any model)
        assert carrier < 1e-12 and noise < 1e-9 and signal < 1e-8


def test_back_surface_follows_an_optimized_angle():
    """The beamsplitter angle as an optimized parameter: the back surface (Snell's law in the
    component function) and everything else follow it, as in a setup built at that angle."""
    from differometor_fast.utils import set_value

    frequencies = np.geomspace(2, 3000, 5)
    pairs = [("bs", "alpha"), ("mx", "tuning")]
    arrays, _ = _build(finesse_suite.refractive(), frequencies, pairs)
    x = np.asarray(dff.initial_parameters(arrays)).copy()
    assert x[0].real == 30
    x[0] = 37.0
    moved = finesse_suite.refractive()
    set_value("bs", "alpha", 37.0, moved)
    reference = dff.simulate(**_build(moved, frequencies)[0])
    jitted = jax.jit(lambda x: dff.simulate(x, **_static(arrays)))(jnp.asarray(x))
    for result in (dff.simulate(x, **_static(arrays)), jitted):
        assert _worst(result, reference) < 1e-9
    # and it differs from the result at 30 degrees by far more than that
    assert _worst(dff.simulate(**_build(finesse_suite.refractive(), frequencies)[0]), reference) > 1e-3


def test_swept_carrier_parameter_keeps_working():
    """A carrier sweep (no swept signal frequency): the corrections ride on the fixed f."""
    setup = finesse_suite.fabry_perot()
    tunings = np.linspace(0.1, 1.0, 4)
    built = {}
    for legacy in (True, False):
        with _testing.legacy_model() if legacy else warnings.catch_warnings():
            arrays, *_ = dff.run_build_step(copy.deepcopy(setup), [("m2", "tuning")], tunings)
        built[legacy] = [np.asarray(v) for v in dff.simulate(**arrays)]
    assert built[False][0].shape == built[True][0].shape
    np.testing.assert_allclose(built[False][0], built[True][0], rtol=1e-12)  # the carrier does not change
    np.testing.assert_allclose(built[False][2], built[True][2], rtol=1e-6)


@pytest.mark.slow
def test_uifo_problem_is_built_with_the_model():
    """``make_uifo_problem``: the three builds carry the corrections, the fast core runs on
    them, and dfbench's own evaluation of the same arrays agrees."""
    pytest.importorskip("dfbench")
    from differometor_fast import reference as R

    seed = 1491006541
    with _testing.legacy_model():
        plain = dff.make_uifo_problem(size=3, topology_seed=seed)
    problem = dff.make_uifo_problem(size=3, topology_seed=seed)
    for name in ("_q_arrays", "_ampl_arrays", "_freq_arrays"):
        assert np.shape(getattr(problem, name)["parameters"])[1] > np.shape(getattr(plain, name)["parameters"])[1]
    # a generic design: at the centre of the bounds every tuning is 0 and the dense solver's
    # own gradient is the inaccurate one
    low, high = np.asarray(problem.bounds)
    x = jnp.asarray(low + (high - low) * np.random.default_rng(0).uniform(size=problem.n_params))
    (reference, _), reference_gradient = R.value_and_grad_x(problem, R.differometor_eval_core(problem))(x)
    dff.patch_uifo_problem(problem)
    (loss, _), gradient = R.value_and_grad_x(problem, problem._eval_core)(x)
    assert abs(loss - reference) < 1e-9 * abs(reference)
    assert np.linalg.norm(gradient - reference_gradient) < 1e-6 * np.linalg.norm(reference_gradient)
    # a UIFO has no open port; the sideband frequency moves the objective far below its value
    (legacy_loss, _), _ = R.value_and_grad_x(plain, R.differometor_eval_core(plain))(x)
    assert 0 < abs(loss - legacy_loss) < 1e-6 * abs(legacy_loss)


@pytest.mark.slow
def test_fast_build_false_is_dfbenchs_own_construction():
    pytest.importorskip("dfbench")
    from conftest import problem as dfbench_problem

    seed = 7
    own, plain = dff.make_uifo_problem(size=3, topology_seed=seed, fast_build=False), dfbench_problem(seed)
    for name in ("_q_arrays", "_ampl_arrays", "_freq_arrays"):
        for key, value in getattr(plain, name).items():
            if value is not None and key != "linking_function_indices":
                assert jax.tree.all(
                    jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), getattr(own, name)[key], value)
                )
    for a, b in zip(jax.tree.leaves(own._target_sensitivities), jax.tree.leaves(plain._target_sensitivities)):
        assert np.array_equal(a, b)
