"""``fast_simulate`` as a drop-in for ``differometor.simulate.simulate`` on the three UIFO
setups (space, amplitude and frequency modulation) of one topology."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import points, problem, rel

import difo

SEED = 42


def _refined_simulate(arrays, x, steps=3):
    import differometor.simulate  # noqa: F401

    sim = sys.modules["differometor.simulate"]

    def refined_solve(a, b):
        a, b = a.astype(jnp.complex128), b.astype(jnp.complex128)
        y = jnp.linalg.solve(a, b)
        for _ in range(steps):
            y = y + jnp.linalg.solve(a, b - a @ y)
        return y

    def f(x):
        original = sim.solve
        sim.solve = refined_solve
        try:
            return sim.simulate(**arrays, optimized_parameters=x)
        finally:
            sim.solve = original

    return jax.device_get(jax.jit(f)(x))


@pytest.mark.slow
@pytest.mark.parametrize("setup", ["_q_arrays", "_ampl_arrays", "_freq_arrays"])
def test_fast_simulate_matches_refined_simulate(setup):
    prob = problem(SEED)
    arrays = {k: v for k, v in getattr(prob, setup).items() if k != "optimized_parameters"}
    x = jnp.asarray(points(SEED, prob, n_rand=1, n_edge=0)["rand0"])
    fast = jax.device_get(jax.jit(lambda x: difo.fast_simulate(**arrays, optimized_parameters=x))(x))
    ref = _refined_simulate(arrays, x)
    names = ("carrier", "signal", "noise")
    for name, a, b in zip(names, fast, ref):
        assert a.shape == b.shape, name
        err = rel(np.asarray(a, complex).view(float), np.asarray(b, complex).view(float))
        assert err <= 1e-11, (setup, name, err)


@pytest.mark.slow
def test_other_sweep_lengths_match_refined_simulate():
    prob = problem(SEED)
    arrays = {k: v for k, v in prob._q_arrays.items() if k != "optimized_parameters"}
    arrays["signal_changing_values"] = np.asarray(arrays["signal_changing_values"])[:, ::5]
    x = jnp.asarray(points(SEED, prob, n_rand=1, n_edge=0)["rand0"])
    fast = jax.device_get(jax.jit(lambda x: difo.fast_simulate(**arrays, optimized_parameters=x))(x))
    for name, a, b in zip(("carrier", "signal", "noise"), fast, _refined_simulate(arrays, x)):
        assert a.shape == b.shape, name
        assert rel(np.asarray(a, complex).view(float), np.asarray(b, complex).view(float)) <= 1e-11, name


def test_traced_index_arrays_rejected():
    prob = problem(SEED)
    arrays = {k: v for k, v in prob._q_arrays.items() if k != "optimized_parameters"}
    x = jnp.asarray(points(SEED, prob, n_rand=1, n_edge=0)["rand0"])

    @jax.jit
    def f(arrays, x):
        return difo.fast_simulate(**arrays, optimized_parameters=x)

    with pytest.raises(TypeError, match="concrete"):
        f(arrays, x)


@pytest.mark.parametrize("values", [np.array([]), np.zeros((1, 0)), 5.0, np.ones((5, 2)), np.ones((2, 3))])
def test_malformed_sweeps_are_rejected_up_front(values):
    """An empty sweep used to warn about the host route and then fail inside JAX with
    ZeroDivisionError; a scalar or a wrongly shaped sweep failed later with an IndexError or
    a broadcasting error."""
    setup, pairs = difo.setups.aligo()[:2]
    with pytest.raises(ValueError, match="changing_values"):
        difo.run(setup, [("f", "frequency")], values)
    for good in (np.ones(3), np.ones((1, 3))):
        difo.run(setup, [("f", "frequency")], good)


def _cavity(source_port="right", target_port="left", detector_port="right"):
    setup = difo.Setup()
    setup.add("laser", "l0", power=1)
    setup.add("mirror", "m1", transmissivity=0.5, loss=0)
    setup.add("mirror", "m2", transmissivity=1, loss=0)
    setup.space("l0", "m1", length=1)
    setup.space("m1", "m2", length=1, source_port=source_port, target_port=target_port)
    setup.add("detector", "out", target="m2", port=detector_port, direction="out")
    return setup


@pytest.mark.parametrize(
    "ports", [{"source_port": "rigth"}, {"source_port": "top"}, {"target_port": "bottom"}, {"detector_port": "top"}]
)
def test_unknown_ports_are_rejected(ports):
    """A port the component does not have used to fall back to a neighbouring matrix row
    (1.5 W out of a 1 W laser) or to the left port."""
    setup = _cavity()
    assert "m2" in setup.nodes and "m3" not in setup.nodes
    difo.run(setup)
    with pytest.raises(ValueError, match="port"):
        difo.run(_cavity(**ports))


def test_unknown_optimization_pairs_are_rejected():
    setup, pairs = difo.setups.aligo()[:2]
    with pytest.raises(ValueError, match="srm_tunning"):
        difo.run_build_step(setup, [("f", "frequency")], [[10.0]], [*pairs, ("srm", "tunning")])


def test_sweeping_a_linked_source_is_rejected():
    """Links are evaluated once on the base row, before the sweep expands it: sweeping the
    laser power of Voyager's amplitude-modulation setup left its signal amplitude
    (sqrt of the power) at the base value, 75 % off at 50 W."""
    setup, pairs = difo.setups.voyager("amplitude_modulation")[:2]
    difo.run_build_step(setup, [("f", "frequency")], [[10.0, 100.0]], pairs)
    with pytest.raises(ValueError, match="l0_power"):
        difo.run_build_step(setup, [("l0", "power")], [[50.0, 300.0]], pairs)


def test_repeated_builds_reuse_linking_functions():
    from difo.build import LINKING_FUNCTIONS

    setup, pairs = difo.setups.voyager("amplitude_modulation")[:2]
    difo.run_build_step(setup, [("f", "frequency")], [[10.0]], pairs)
    count = len(LINKING_FUNCTIONS)
    for _ in range(3):
        difo.run_build_step(setup, [("f", "frequency")], [[10.0]], pairs)
    assert len(LINKING_FUNCTIONS) == count


def test_jax_engine_without_noise_detectors():
    """No qnoised/qhd detector: the refinement loop reduced an empty noise solve with max."""
    from difo import _profile

    old = _profile.profile()
    native = difo.run(_cavity())
    difo.configure(profile="jax")
    try:
        engine = difo.run(_cavity())
    finally:
        difo.configure(profile=old)
    assert np.shape(engine[2]) == np.shape(native[2])
    assert rel(engine[0], native[0]) < 1e-12 and rel(engine[1], native[1]) < 1e-12


@pytest.mark.parametrize("change", [-1, 1])
def test_wrong_number_of_optimized_parameters_is_rejected(change):
    """One value too few gave all-NaN outputs (eager) or 'Singular optical system' (jit);
    one too many was ignored."""
    setup, pairs = difo.setups.aligo()[:2]
    arrays = difo.run_build_step(setup, [("f", "frequency")], [[10.0, 100.0]], pairs)[0]
    arrays.pop("optimized_parameters")
    x = np.asarray(difo.initial_parameters(arrays)).real
    wrong = np.resize(x, x.size + change)
    with pytest.raises(ValueError, match="optimized_parameters"):
        difo.simulate(wrong, **arrays)
    with pytest.raises(ValueError, match="optimized_parameters"):
        jax.jit(lambda y: difo.simulate(y, **arrays))(wrong)
    with pytest.raises(ValueError, match="optimized_parameters"):
        difo.host.simulate(wrong, arrays)
    with pytest.raises(ValueError, match="optimized_parameters"):
        difo.simulate_batch(wrong[None], arrays)


def test_duplicate_names_are_rejected():
    """Adding a node or space again replaced it but kept the old entries in ``parameters``."""
    setup = _cavity()
    with pytest.raises(ValueError, match="already"):
        setup.add("mirror", "m1", transmissivity=0.1)
    with pytest.raises(ValueError, match="already"):
        setup.space("m1", "m2", length=2)
