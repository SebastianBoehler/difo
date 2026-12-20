"""Public simulation API on real Metal hardware, with the CPU as reference."""

import platform
import sys

import numpy as np
import pytest

import difo
from difo import _fused, _host, _profile

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0]) < 15,
    reason="requires Apple Silicon and macOS 15 or newer",
)


@pytest.fixture(autouse=True)
def restore_device():
    previous = _profile.device(), _profile.profile()
    difo.configure(device="cpu")
    try:
        yield
    finally:
        difo.configure(device=previous[0], profile=previous[1])


def compare(actual, expected, tolerance=1e-12):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    error = np.linalg.norm(actual - expected)
    assert error <= tolerance * max(np.linalg.norm(expected), np.finfo(float).tiny)


def cavity(detectors):
    s = difo.Setup()
    s.add("laser", "source", power=5)
    s.add("mirror", "input", transmissivity=0.01)
    s.add("mirror", "end", transmissivity=0.001, tuning=0.15)
    s.space("source", "input", length=1)
    s.space("input", "end", length=750)
    s.add("frequency", "f", frequency=100)
    s.add("signal", "strain", target="input_end")
    s.add("detector", "out", target="end", port="right", direction="out")
    for mirror, port in [("end", "right"), ("input", "left")][:detectors]:
        s.add("qnoised", f"noise-{mirror}", target=mirror, port=port, direction="out")
    return s, [("source", "power"), ("end", "tuning")]


@pytest.mark.parametrize("detectors", [0, 1, 2])
@pytest.mark.parametrize("rows", [1, 13])
def test_custom_setup(detectors, rows):
    setup, pairs = cavity(detectors)
    sweep = np.geomspace(20, 1700, rows)
    args = setup, [("f", "frequency")], sweep, pairs
    expected = difo.run(*args)[:3]
    arrays, *_ = difo.run_build_step(*args)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    designs = np.stack([x, x * 1.01, x * 0.97])[None]
    outputs, transpose = difo.vjp(designs, arrays)
    rng = np.random.default_rng(16)
    cts = tuple(rng.normal(size=a.shape) / (np.linalg.norm(a) or 1) for a in outputs)
    reference = transpose(cts)
    difo.configure(device="metal")
    for got, known in zip(difo.run(*args)[:3], expected, strict=True):
        compare(got, known)
    actual, pull = difo.vjp(designs, arrays)
    report = difo.info()
    assert report["last_call"]["engine"] == "metal"
    assert report["gpu_count"] == 1 and report["gpus"][0]["name"]
    assert _host.front(arrays).context._native.sweep.stats[1] > 0
    for got, known in zip(actual, outputs, strict=True):
        compare(got, known)
    difo.simulate_batch(designs[:, :1], arrays)
    compare(pull(cts), reference, 1e-9)
    compare(pull(cts), reference, 1e-9)
    difo.configure(device="cpu")
    assert not hasattr(_host.front(arrays).context._native, "sweep")


@pytest.mark.parametrize("size", [2, 3, 4, 5])
def test_uifo(size):
    setup, pairs, *_ = difo.setups.uifo(size=size, random=True, random_seed=2)
    arrays, ports, *_ = difo.run_build_step(setup, [("f", "frequency")], np.geomspace(20, 5000, 17), pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    designs = np.stack([x, x * (1 - 1e-6)])
    loss = difo.losses.MeanLogSensitivity(np.asarray(ports).ravel())
    values, grads = difo.value_and_grad(loss, designs, arrays)
    difo.configure(device="metal")
    got, gradient = difo.value_and_grad(loss, designs, arrays)
    compare(got, values)
    compare(gradient, grads, 1e-9)


@pytest.mark.parametrize("changing", [("f", "frequency"), ("bs", "tuning")])
def test_voyager(changing):
    setup, pairs = difo.setups.voyager()
    sweep = np.geomspace(20, 3000, 51) if changing[0] == "f" else np.linspace(0.05, 0.6, 11)
    arrays, *_ = difo.run_build_step(setup, [changing], sweep, pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    designs = np.stack([x, x * (1 - 1e-6)])
    values, grads = difo.value_and_grad(difo.losses.mean_log_noise, designs, arrays)
    difo.configure(device="metal")
    got, gradient = difo.value_and_grad(difo.losses.mean_log_noise, designs, arrays)
    compare(got, values)
    compare(gradient, grads, 1e-9)
    import jax

    def objective(x):
        return jax.numpy.log(difo.simulate(x, **arrays)[2]).mean()

    value, grad = jax.jit(jax.vmap(jax.value_and_grad(objective)))(designs)
    compare(value, values)
    compare(grad, grads, 1e-9)
    assert _fused._context(arrays)._native.sweep.stats[1] > 0


def test_dfbench_nonstandard_grid():
    import jax

    from difo.metal import Precise, Screen
    from difo.reference import objective_x
    from difo.utils import sigmoid_bounding

    with pytest.warns(UserWarning, match="size 2"):
        problem = difo.make_fast_problem(42, size=2, n_frequencies=9, allow_unverified=True)
    z = np.random.default_rng(42).normal(0, 2, (4, problem.n_params))
    x = np.asarray(sigmoid_bounding(z, problem.bounds))

    def evaluate():
        objective = objective_x(problem, problem._eval_core)
        return jax.jit(jax.vmap(jax.value_and_grad(objective, has_aux=True)))(x)

    (target, _), reference = evaluate()
    for solver in (Precise, Screen):
        with pytest.raises(NotImplementedError, match="allow_unverified"):
            solver(problem)
        with pytest.warns(UserWarning, match="size 2"):
            instance = solver(problem, allow_unverified=True)
        if solver is Screen:
            np.testing.assert_allclose(instance(x)[0], target, atol=2e-5, rtol=0)
        else:
            values, grads = instance.value_and_grad(x)
            compare(values, target)
            compare(grads, reference, 1e-9)
    difo.configure(device="metal")
    (values, _), grads = evaluate()
    compare(values, target)
    compare(grads, reference, 1e-9)
    for arrays in (problem._q_arrays, problem._ampl_arrays, problem._freq_arrays):
        assert _fused._context(arrays)._native.sweep.stats[1] > 0


def test_sparse_complex_batch_and_chunk_boundaries():
    setup, pairs = cavity(2)
    args = setup, [("f", "frequency")], np.geomspace(20, 2000, 7), pairs
    arrays, *_ = difo.run_build_step(*args)
    x = np.asarray(difo.initial_parameters(arrays), dtype=complex)
    arrays.pop("optimized_parameters")
    designs = x * np.linspace(1, 1 + 1e-6j, 35)[:, None]
    loss = difo.losses.mean_log_noise
    expected, grad = difo.value_and_grad(loss, designs, arrays)
    difo.configure(device="metal")
    sparse, *_ = difo.run_sparse_build_step(*args)
    sparse.pop("optimized_parameters")
    actual, got = difo.value_and_grad(loss, designs, sparse)
    compare(actual, expected)
    compare(got, grad, 1e-9)
    assert difo.info()["last_call"]["chunk_size"] <= 32
    fields = difo.fast_simulate(optimized_parameters=x, **sparse)
    for result, target in zip(fields, difo.simulate(x, **arrays), strict=True):
        compare(result, target)
    with pytest.raises(ValueError, match="default root"):
        difo.fast_simulate(optimized_parameters=x, kind="dense", **arrays)
    with pytest.raises(ValueError, match="JAX-only"):
        difo.configure(profile="jax")


def test_default_profile_directional_derivatives():
    import jax
    import jax.numpy as jnp

    setup, pairs = cavity(1)
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], np.geomspace(30, 400, 3), pairs)
    x = jnp.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")

    def derivatives(device):
        difo.configure(device=device, profile="auto")

        def loss(p):
            return jnp.log(difo.simulate(p, **arrays)[2]).mean()

        return jax.jvp(jax.value_and_grad(loss), (x,), (jnp.ones_like(x),))

    reference = derivatives("cpu")
    result = derivatives("metal")
    for value, expected in zip(jax.tree.leaves(result), jax.tree.leaves(reference), strict=True):
        compare(value, expected, 1e-9)
