"""``import differometor_fast as df`` in place of ``import differometor as df``.

The entry points are compared with the dense solver with 3 float64 refinement steps on every
solve (the refined reference) on the Voyager and aLIGO setups, in all three modulation modes,
for frequency sweeps of several lengths and for carrier sweeps; ``run`` and the patch are
compared with the differometor package itself."""

import sys
import warnings

import differometor
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import rel
from differometor import setups

import differometor_fast as df
from differometor_fast import _dense as REFERENCE
from differometor_fast import dropin

DIFFEROMETOR = sys.modules["differometor.simulate"]
MODES = ["space_modulation", "amplitude_modulation", "frequency_modulation"]
TOL = 1e-11


def _refined_solve(a, b):
    a, b = a.astype(jnp.complex128), b.astype(jnp.complex128)
    y = jnp.linalg.solve(a, b)
    for _ in range(3):
        y = y + jnp.linalg.solve(a, b - a @ y)
    return y


def _refined(arrays, x):
    original = REFERENCE.solve
    REFERENCE.solve = _refined_solve
    try:
        return jax.device_get(jax.jit(lambda x: dropin.REFERENCE_SIMULATE(**arrays, optimized_parameters=x))(x))
    finally:
        REFERENCE.solve = original


def _build(name, mode, changing, values, seed=0):
    """Build arrays (without optimized_parameters) and a point 1 % away from the setup's values."""
    setup, pairs = getattr(setups, name)(mode)
    arrays, *_ = differometor.run_build_step(setup, changing, values, pairs)
    arrays.pop("optimized_parameters")
    x = np.asarray(df.initial_parameters(arrays))
    return arrays, jnp.asarray(x * (1 + 0.01 * np.random.default_rng(seed).normal(size=x.shape)))


def _views(a):
    return np.atleast_1d(np.asarray(a, complex)).view(float)


def _assert_close(fast, ref):
    for label, a, b in zip(("carrier", "signal", "noise"), fast, ref):
        assert a.shape == b.shape, label
        assert rel(_views(a), _views(b)) <= TOL, (label, rel(_views(a), _views(b)))


def _frequencies(n, lo=20, hi=5000):
    return jnp.logspace(np.log10(lo), np.log10(hi), n)[None]


def test_simulate_has_differometors_signature():
    import inspect

    for reference in (dropin.REFERENCE_SIMULATE, DIFFEROMETOR.simulate):
        assert list(inspect.signature(df.simulate).parameters) == list(inspect.signature(reference).parameters)
    for name in ("run_build_step", "run_simulation_step", "run", "run_setups"):
        ours, theirs = inspect.signature(getattr(df, name)), inspect.signature(getattr(DIFFEROMETOR, name))
        assert list(ours.parameters) == list(theirs.parameters), name
        assert [p.default for p in ours.parameters.values()] == [p.default for p in theirs.parameters.values()]


def test_namespace_covers_differometor():
    public = [
        n for n in dir(differometor) if not n.startswith("_") and not isinstance(getattr(differometor, n), type(sys))
    ]
    assert [n for n in public if not hasattr(df, n)] == []


@pytest.mark.parametrize("name", ["voyager", "aligo"])
def test_simulate_matches_refined_reference(name):
    arrays, x = _build(name, "space_modulation", [("f", "frequency")], _frequencies(7))
    fast = jax.device_get(jax.jit(lambda x: df.simulate(x, **arrays))(x))
    _assert_close(fast, _refined(arrays, x))


@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 100])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ["voyager", "aligo"])
def test_frequency_sweeps(name, mode, n):
    arrays, x = _build(name, mode, [("f", "frequency")], _frequencies(n))
    fast = jax.device_get(jax.jit(lambda x: df.simulate(x, **arrays))(x))
    _assert_close(fast, _refined(arrays, x))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["voyager", "aligo"])
def test_low_frequency_sweep(name):
    arrays, x = _build(name, "space_modulation", [("f", "frequency")], _frequencies(50, 1, 10))
    fast = jax.device_get(jax.jit(lambda x: df.simulate(x, **arrays))(x))
    _assert_close(fast, _refined(arrays, x))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["voyager", "aligo"])
def test_carrier_sweep(name):
    setup, pairs = getattr(setups, name)("space_modulation")
    tuning = [p for p in pairs if p[1] == "tuning"][:1]
    arrays, x = _build(name, "space_modulation", tuning, jnp.linspace(-5, 5, 13)[None])
    fast = jax.device_get(jax.jit(lambda x: df.simulate(x, **arrays))(x))
    _assert_close(fast, _refined(arrays, x))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["voyager", "aligo"])
def test_gradient_matches_refined_reference(name):
    arrays, x = _build(name, "space_modulation", [("f", "frequency")], _frequencies(100))

    def loss(simulate):
        def f(x):
            _, signal, noise = simulate(x)
            return jnp.sum(jnp.log(noise / jnp.abs(signal[0])))

        return jax.jit(jax.value_and_grad(f))

    v, g = loss(lambda x: df.simulate(x, **arrays))(x)

    original = REFERENCE.solve
    REFERENCE.solve = _refined_solve
    try:
        v_ref, g_ref = loss(lambda x: dropin.REFERENCE_SIMULATE(x, **arrays))(x)
    finally:
        REFERENCE.solve = original
    assert rel(v, v_ref) <= 1e-13
    assert rel(g, g_ref) <= 1e-11


def test_run_matches_differometor_run(legacy_model):
    setup, _ = setups.aligo()
    f = jnp.logspace(1, 3.7, 20)
    ours = df.run(setup, [("f", "frequency")], f)
    theirs = differometor.run(setup, [("f", "frequency")], f)
    assert all(np.array_equal(a, b) for a, b in zip(ours[3:], theirs[3:]))  # port metadata
    for a, b in zip(ours[:3], theirs[:3]):  # plain differometor is off by ~5e-11 here; parity is tested above
        assert rel(_views(a), _views(b)) <= 1e-9


def test_run_with_optimization_pairs_uses_setup_values():
    setup, pairs = setups.aligo()
    f = jnp.logspace(1, 3.7, 5)
    with_pairs = df.run(setup, [("f", "frequency")], f, pairs)
    without = df.run(setup, [("f", "frequency")], f)
    for a, b in zip(with_pairs[:3], without[:3]):
        assert rel(_views(a), _views(b)) <= 1e-12


def test_patch_routes_differometor_through_fast_engine_and_restores():
    setup, _ = setups.aligo()
    f = jnp.logspace(1, 3.7, 5)
    fast = df.run(setup, [("f", "frequency")], f)
    with df.patch_differometor():
        assert df.differometor_patched() and differometor.simulate is df.simulate
        patched = differometor.run(setup, [("f", "frequency")], f)
        assert differometor.run_build_step is df.run_build_step is DIFFEROMETOR.run_build_step
    assert not df.differometor_patched() and differometor.simulate is DIFFEROMETOR.simulate
    assert differometor.simulate.__module__ == DIFFEROMETOR.run_build_step.__module__ == "differometor.simulate"
    assert DIFFEROMETOR.run_simulation_step.__module__ == "differometor.simulate"
    for a, b in zip(patched[:3], fast[:3]):
        assert np.array_equal(a, b)


def test_traced_index_arrays_fall_back_to_the_dense_solver():
    setup, pairs = setups.aligo()
    arrays, *_ = differometor.run_build_step(setup, [("f", "frequency")], _frequencies(5), pairs)
    arrays["optimized_parameters"] = df.initial_parameters(arrays)
    with pytest.warns(UserWarning, match="traced index arrays"):
        traced = jax.jit(df.simulate)(**arrays)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        concrete = df.run_simulation_step(arrays, jit_simulation=True)
    for a, b in zip(traced, concrete):  # the fallback is one unrefined solve (~1e-11 off, see above)
        assert rel(_views(a), _views(b)) <= 1e-9


def test_simulate_options():
    old = df.set_simulate_options(kind="dense")
    try:
        assert df.simulate_options()["kind"] == "dense"
        with pytest.raises(ValueError):
            df.set_simulate_options(kind="nope")
    finally:
        df.set_simulate_options(**old)
    assert df.simulate_options() == old
