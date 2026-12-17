"""Native NumPy optimization, including a process that cannot import JAX."""

import numpy as np
import pytest
from conftest import fresh

import difo
from difo import _native

pytestmark = pytest.mark.skipif(not _native.available(), reason="needs the native kernel")


def test_numpy_optimization_without_jax():
    fresh(
        """
import sys
from importlib.abc import MetaPathFinder

class RefuseJax(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "jax" or name.startswith("jax."):
            raise ModuleNotFoundError(name=name)

sys.meta_path.insert(0, RefuseJax())
import numpy as np
import difo

setup, pairs = difo.setups.aligo("amplitude_modulation")
arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], np.array([100.0]), pairs)
x = difo.initial_parameters(arrays).real
arrays.pop("optimized_parameters")
designs = np.stack((x, x * (1 + 1e-5)))[None, ...]

def loss(c, s, n):
    return np.log(n), (np.zeros_like(c), np.zeros_like(s), 1 / n)

batched = difo.simulate_batch(designs, arrays)
values, gradients = difo.value_and_grad(loss, designs, arrays)
outputs, pullback = difo.vjp(designs, arrays)
np.testing.assert_allclose(pullback(loss(*outputs)[1]), gradients)
np.testing.assert_allclose(difo.value_and_grad(difo.losses.mean_log_noise, designs, arrays)[1], gradients)
assert values.shape == (1, 2) and gradients.shape == designs.shape
for i, x in enumerate(designs[0]):
    for actual, expected in zip(batched, difo.simulate(x, **arrays)):
        np.testing.assert_allclose(actual[0, i], expected, rtol=1e-12)
    value, grad = difo.value_and_grad(loss, x, arrays)
    np.testing.assert_allclose(values[0, i], value, rtol=1e-12)
    np.testing.assert_allclose(gradients[0, i], grad, rtol=1e-12, atol=1e-12)

empty = designs[:, :0]
for objective in (difo.losses.mean_log_noise, difo.losses.MeanLogSensitivity(0)):
    values, gradients = difo.value_and_grad(objective, empty, arrays)
    assert values.shape == (1, 0) and gradients.shape == empty.shape

assert "jax" not in sys.modules
for _ in range(2):
    try:
        difo.configure(profile="cold")
    except ModuleNotFoundError as exc:
        assert exc.name == "jax" and "difo[jax]" in str(exc), str(exc)
    else:
        raise AssertionError("Expected the missing JAX extra to be reported")
""",
    )


def test_native_batch_gradient_matches_jax():
    jax = pytest.importorskip("jax")
    setup, pairs = difo.setups.voyager()
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], np.geomspace(20, 5000, 51), pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    designs = np.stack((x, x * (1 + 1e-6)))

    def loss(carrier, signal, noise):
        value = np.log(noise).mean(axis=-1)
        return value, (np.zeros_like(carrier), np.zeros_like(signal), 1.0 / noise / noise.shape[-1])

    def jax_loss(x):
        return jax.numpy.log(difo.simulate(x, **arrays)[2]).mean()

    value, gradient = difo.value_and_grad(loss, designs, arrays)
    ref_value, ref_grad = jax.jit(jax.vmap(jax.value_and_grad(jax_loss)))(designs)
    np.testing.assert_allclose(value, ref_value, rtol=1e-10)
    np.testing.assert_allclose(gradient, ref_grad, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("changing", [("f", "frequency"), ("bs", "tuning")])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_mean_log_sensitivity_reuses_the_current_sweep_factor(changing, dtype):
    setup, pairs = difo.setups.voyager()
    sweep = np.geomspace(20, 5000, 73) if changing[0] == "f" else np.linspace(0.05, 0.6, 73)
    arrays, ports, *_ = difo.run_build_step(setup, [changing], sweep, pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real.astype(dtype)
    if dtype == np.complex128:
        x = x + 1j * 1e-3 * (1 + np.arange(x.size))
    arrays.pop("optimized_parameters")
    designs = np.stack((x, x * (1 - 1e-6)))[None, ...]
    loss = difo.losses.MeanLogSensitivity(np.asarray(ports).ravel(), noise_detector=-1)

    for parameters in (x, designs):
        value, gradient = difo.value_and_grad(loss, parameters, arrays)
        outputs, pullback = difo.vjp(parameters, arrays)
        expected_value, cotangents = loss(*outputs)
        assert gradient.dtype == dtype
        np.testing.assert_allclose(value, expected_value, rtol=1e-12)
        np.testing.assert_allclose(gradient, pullback(cotangents), rtol=1e-8, atol=1e-8)


def test_long_frequency_sweep_gradients_match_short_sweep():
    setup, pairs, *_ = difo.setups.uifo(size=4, random=True, random_seed=2)
    frequencies = np.geomspace(20, 5000, 1000)

    def run(frequencies):
        arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], frequencies, pairs)
        x = np.asarray(difo.initial_parameters(arrays)).real
        arrays.pop("optimized_parameters")

        def loss(c, s, n):
            ct = np.zeros_like(n)
            ct[..., 0] = 1 / n[..., 0]
            return np.log(n[..., 0]).sum(), (np.zeros_like(c), np.zeros_like(s), ct)

        return difo.value_and_grad(loss, x, arrays)

    short_value, short_gradient = run(frequencies[:2])
    long_value, long_gradient = run(frequencies)
    np.testing.assert_allclose(long_value, short_value, rtol=1e-12)
    np.testing.assert_allclose(long_gradient, short_gradient, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("carrier_points", [1, 7])
@pytest.mark.parametrize(
    "loss",
    [
        difo.losses.mean_log_noise,
        difo.losses.mean_power(-1),
        difo.losses.MeanLogSensitivity(-1, noise_detector=1),
        difo.losses.MeanLogSensitivity([-2, -1]),
    ],
)
def test_output_cotangents_match_directional_derivative(loss, carrier_points):
    rng = np.random.default_rng(145)

    def complex_normal(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    carrier = complex_normal((2, 3, carrier_points))
    signal = complex_normal((2, 7, 7))
    noise = rng.uniform(1, 2, (2, 2, 7))
    outputs = (carrier, signal, noise)
    directions = (complex_normal(carrier.shape), complex_normal(signal.shape), rng.normal(size=noise.shape))
    value, cotangents = loss(*outputs)
    if hasattr(loss, "value"):
        np.testing.assert_array_equal(loss.value(*outputs), value)
    analytic = sum((ct * direction).real.reshape(2, -1).sum(axis=-1) for ct, direction in zip(cotangents, directions))
    step = 1e-6
    high = loss(*(v + step * d for v, d in zip(outputs, directions)))[0]
    low = loss(*(v - step * d for v, d in zip(outputs, directions)))[0]
    np.testing.assert_allclose(analytic, (high - low) / (2 * step), rtol=1e-7, atol=1e-11)


def test_grouped_frequency_gradients_match_independent_rows():
    setup, pairs = difo.setups.aligo("space_modulation")
    frequencies = np.array([43.0, 1700.0, 19.0, 43.0])
    arrays, ports, *_ = difo.run_build_step(setup, [("f", "frequency")], frequencies, pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    loss = difo.losses.MeanLogSensitivity(np.asarray(ports).ravel())
    designs = np.stack((x, x * (1 - 1e-6)))

    # A single frequency bypasses hoisting and computes every component independently.
    sweep = arrays["signal_changing_values"]
    rows = [
        difo.value_and_grad(loss, designs, dict(arrays, signal_changing_values=sweep[:, i : i + 1]))
        for i in range(len(frequencies))
    ]
    values, gradients = difo.value_and_grad(loss, designs, arrays)
    np.testing.assert_allclose(values, np.mean([v for v, _ in rows], axis=0), rtol=1e-13)
    np.testing.assert_allclose(gradients, np.mean([g for _, g in rows], axis=0), rtol=1e-10, atol=1e-10)


def test_parallel_sweeps_and_uneven_batches_preserve_design_order(monkeypatch):
    from difo import _hardware

    setup, pairs = difo.setups.aligo("space_modulation")
    frequencies = np.geomspace(5.0, 5000.0, 103)
    arrays, ports, *_ = difo.run_build_step(setup, [("f", "frequency")], frequencies, pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    designs = x * np.linspace(0.99999, 1.0, 13)[:, None]
    loss = difo.losses.MeanLogSensitivity(np.asarray(ports).ravel())

    monkeypatch.setattr(_hardware, "threads", lambda: 1)
    expected = difo.simulate_batch(designs, arrays)
    values, gradients = difo.value_and_grad(loss, designs, arrays)

    monkeypatch.setattr(_hardware, "threads", lambda: 5)
    for i in [3, 3, 8]:
        for actual, reference in zip(difo.simulate(designs[i], **arrays), expected, strict=True):
            np.testing.assert_array_equal(actual, reference[i])
    for actual, reference in zip(difo.simulate_batch(designs[::-1], arrays), expected, strict=True):
        np.testing.assert_array_equal(actual, reference[::-1])
    v, g = difo.value_and_grad(loss, designs[::-1], arrays)
    np.testing.assert_array_equal(v, values[::-1])
    np.testing.assert_array_equal(g, gradients[::-1])
