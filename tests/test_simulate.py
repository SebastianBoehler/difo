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


@pytest.mark.parametrize("values", [np.array([]), np.zeros((1, 0))])
def test_empty_sweep_is_rejected_up_front(values):
    """An empty sweep used to warn about the host route and then fail inside JAX with
    ZeroDivisionError."""
    setup, pairs = difo.setups.aligo()[:2]
    with pytest.raises(ValueError, match="at least one point"):
        difo.run(setup, [("f", "frequency")], values)
