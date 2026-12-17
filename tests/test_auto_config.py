"""Concrete automatic routing and chunked differentiation."""

import numpy as np
import pytest

import difo
from difo import _autotune, _hardware, _native, _profile


def test_auto_threads_respect_cpu_budget(monkeypatch):
    for name in ("DIFO_NATIVE_THREADS", "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK", "XLA_FLAGS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_hardware, "cpu", lambda: _hardware.CPU(logical=16, physical=8, quota=6.5))
    assert _hardware.threads() == 6
    monkeypatch.setenv("OMP_NUM_THREADS", "4,2")
    assert _hardware.threads() == 4
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    assert _hardware.threads() == 3
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    assert _hardware.threads() == 1
    monkeypatch.setenv("DIFO_NATIVE_THREADS", "auto")
    assert _hardware.threads() == 1
    monkeypatch.setattr(_hardware, "_threads", "auto")
    difo.configure(threads=2)
    assert _hardware.threads() == 2
    with pytest.raises(ValueError, match="positive integer"):
        difo.configure(chunk_size=0)


@pytest.fixture
def designs():
    setup, pairs = difo.setups.aligo()
    arrays, ports, *_ = difo.run_build_step(setup, [("f", "frequency")], np.linspace(70, 140, 9), pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    return x * np.linspace(0.999999, 1, 6).reshape(2, 3, 1), arrays, np.asarray(ports).ravel()


@pytest.fixture
def restore_settings():
    saved = _profile.profile(), _profile.device(), _hardware._threads, _hardware._chunk_size
    yield
    difo.configure(profile=saved[0], device=saved[1], threads=saved[2], chunk_size=saved[3])


@pytest.mark.skipif(not _native.available(), reason="needs the native kernel")
def test_cpu_chunks_preserve_shapes_and_values(designs, restore_settings, monkeypatch):
    x, arrays, _ = designs
    loss = lambda c, s, n: difo.losses.mean_log_noise(c, s, n)
    difo.configure(device="cpu", chunk_size="auto")
    expected = difo.simulate_batch(x, arrays)
    expected_value, expected_grad = difo.value_and_grad(loss, x, arrays)
    difo.configure(chunk_size=4, threads=2)
    actual = difo.simulate_batch(x, arrays)
    assert difo.info()["last_call"]["chunk_size"] == 4
    assert difo.info()["last_call"]["threads"] == 2
    value, grad = difo.value_and_grad(loss, x, arrays)
    for a, b in zip((*actual, value, grad), (*expected, expected_value, expected_grad)):
        np.testing.assert_array_equal(a, b)
    fused_value, fused_grad = difo.value_and_grad(difo.losses.mean_log_noise, x, arrays)
    np.testing.assert_array_equal(fused_value, expected_value)
    np.testing.assert_array_equal(fused_grad, expected_grad)
    work = _autotune.Work.from_arrays(arrays)
    limit = int(((32 << 20) + 15 * work.output_bytes) / 0.65) + 1
    monkeypatch.setattr(_hardware, "available_ram", lambda: limit)
    difo.configure(chunk_size="auto")
    for a, b in zip(difo.simulate_batch(x, arrays), expected):
        np.testing.assert_array_equal(a, b)
    assert difo.info()["last_call"]["chunk_size"] == 4


@pytest.mark.skipif(not _native.available(), reason="needs the native kernel")
def test_native_sensitivity_uses_chunks_and_worker_limit(designs, restore_settings, monkeypatch):
    x, arrays, ports = designs
    objective = difo.losses.MeanLogSensitivity(ports)
    difo.configure(device="cpu", threads=1, chunk_size="auto")
    expected = difo.value_and_grad(objective, x, arrays)
    library = _native._library()
    set_limit = library.difo_set_worker_limit
    limits = []

    def record_limit(limit):
        limits.append(limit)
        set_limit(limit)

    monkeypatch.setattr(library, "difo_set_worker_limit", record_limit)
    difo.configure(threads=2, chunk_size=1)
    actual = difo.value_and_grad(objective, x, arrays)
    call = difo.info()["last_call"]
    assert call["engine"] == "native" and call["chunk_size"] == 1
    assert limits and set(limits) == {2}
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not _native.available(), reason="needs the native kernel")
def test_gpu_chunks_keep_tail_and_cotangent(designs, restore_settings):
    if not _autotune.gpu_devices():
        pytest.skip("needs a GPU backend")
    x, arrays, _ = designs
    objective = difo.losses.mean_log_noise
    difo.configure(device="cpu", chunk_size="auto")
    expected = difo.simulate_batch(x, arrays)
    value, grad = difo.value_and_grad(objective, x, arrays)
    difo.configure(device="gpu", chunk_size=4)
    actual = difo.simulate_batch(x, arrays)
    info = difo.info()["last_call"]
    assert info["device"] == "gpu" and info["chunk_size"] == 4 and info["batch"] == 6
    for a, b in zip(actual, expected):
        assert np.linalg.norm(a - b) <= 1e-9 * np.linalg.norm(b)
    for loss in (objective, lambda c, s, n: objective(c, s, n)):
        gpu_value, gpu_grad = difo.value_and_grad(loss, x, arrays)
        np.testing.assert_allclose(gpu_value, value, rtol=1e-9)
        assert np.linalg.norm(gpu_grad - grad) <= 1e-7 * np.linalg.norm(grad)


def test_eager_and_empty_environment_variables_restore_the_default(monkeypatch):
    """configure(eager=...) had no way back to the default (None keeps the setting), and an
    empty DIFO_* variable made `import difo` fail."""
    from conftest import fresh

    monkeypatch.setattr(_profile, "_eager", None)
    assert _profile.automatic_device() == (_profile._device == "auto" and _profile._requested == "auto")
    before = _profile.automatic_device()
    difo.configure(eager="host")
    assert _profile.eager_host() and not _profile.automatic_device()
    difo.configure(eager="auto")
    assert _profile._eager is None and _profile.automatic_device() == before
    fresh(
        """
import os
for name in ('DIFO_PROFILE', 'DIFO_EAGER', 'DIFO_BUILD', 'DIFO_DEVICE', 'DIFO_NATIVE_THREADS'):
    os.environ[name] = ''
import difo
from difo import _hardware, _profile
assert _profile.profile() == 'auto' and _profile._eager is None
assert _hardware.threads() == _hardware.cpu().threads
"""
    )


@pytest.mark.parametrize("changing", [("f", "frequency"), ("bs", "tuning")])
def test_compiled_sensitivity_matches_separate_pullback(changing, restore_settings):
    pytest.importorskip("jax")
    setup, pairs = difo.setups.aligo()
    arrays, ports, *_ = difo.run_build_step(setup, [changing], np.array([1.0, 2.0]), pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    loss = difo.losses.MeanLogSensitivity(np.asarray(ports).ravel(), noise_detector=-1)
    difo.configure(profile="jax", device="cpu")
    value, gradient = difo.value_and_grad(loss, x, arrays)
    out, pb = difo.vjp(x, arrays)
    ref, ct = loss(*out)
    np.testing.assert_allclose(value, ref, rtol=1e-11)
    np.testing.assert_allclose(gradient, pb(ct), rtol=1e-8, atol=1e-9)
