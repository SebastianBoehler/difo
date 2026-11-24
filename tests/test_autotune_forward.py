"""Automatic device placement for native-eligible forward batches."""

from types import SimpleNamespace

import pytest

from difo import _autotune, _hardware, _profile

_ALIGO = _autotune.Work(rows=1000, carrier=36, carrier_rows=1, signal=82, entries=200, detectors=1)
_MICHELSON = _autotune.Work(rows=1000, carrier=18, carrier_rows=1, signal=42, entries=104, detectors=1)
_CAVITY = _autotune.Work(rows=1000, carrier=10, carrier_rows=1, signal=25, entries=67, detectors=1)
_A100 = "NVIDIA A100-PCIE-40GB"
_RTX = "NVIDIA GeForce RTX 2080 Ti"


@pytest.mark.parametrize(
    ("device_kind", "threads", "work", "batch", "use_gpu"),
    [
        (_A100, 8, _ALIGO, 1, False),
        (_A100, 8, _ALIGO, 32, True),
        (_A100, 16, _ALIGO, 32, False),
        (_A100, 8, _MICHELSON, 32, False),
        (_A100, 8, _CAVITY, 64, True),
        (_RTX, 16, _ALIGO, 32, False),
        (None, 8, _ALIGO, 32, False),
    ],
)
def test_forward_device_placement(monkeypatch, device_kind, threads, work, batch, use_gpu):
    device = SimpleNamespace(device_kind=device_kind)
    monkeypatch.setattr(_profile, "device", lambda: "auto")
    monkeypatch.setattr(_profile, "gpu_device", lambda: None)
    monkeypatch.setattr(_profile, "automatic_device", lambda: True)
    monkeypatch.setattr(_hardware, "threads", lambda: threads)
    monkeypatch.setattr(_autotune, "gpu_devices", lambda: (device,) if device_kind else ())

    selected = _autotune.choose(work, batch, native=True, gradient=False, sensitivity=False)
    assert selected is (device if use_gpu else None)
