"""Device policy for concrete solves and diagnostics."""

from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache

from . import _hardware, _lazy, _profile

_last = ContextVar("difo_last_call", default=None)
_MIB = 1024**2


@dataclass(frozen=True)
class Work:
    rows: int
    carrier: int
    carrier_rows: int
    signal: int
    entries: int
    detectors: int

    @classmethod
    def from_arrays(cls, arrays):
        return cls(
            max(arrays[f"{name}_changing_values"].shape[1] for name in ("signal", "carrier")),
            arrays["carrier_matrix"].shape[0],
            arrays["carrier_changing_values"].shape[1],
            arrays["signal_matrix"].shape[0],
            sum(arrays[key].shape[-1] for key in ("signal_matrix_indices", "noise_system_matrix_indices")),
            arrays["noise_selection_vectors"].shape[0],
        )

    @property
    def operations(self):
        return self.rows * (self.signal + self.entries)

    @property
    def output_bytes(self):
        return 16 * (self.carrier * self.carrier_rows + self.signal * self.rows) + 8 * self.detectors * self.rows


def _accelerator_possible():
    platforms = os.environ.get("JAX_PLATFORMS") or os.environ.get("JAX_PLATFORM_NAME", "")
    if platforms and not {"gpu", "cuda", "rocm", "metal"}.intersection(platforms.lower().split(",")):
        return False
    return _lazy.loaded() or _profile._accelerator_plugins()


@cache
def _gpu_devices():
    from ._lazy import jax

    try:
        return tuple(jax.local_devices(backend="gpu"))
    except (RuntimeError, ModuleNotFoundError):
        return ()


def gpu_devices(*, probe=False):
    if probe or _accelerator_possible():
        return _gpu_devices()
    return ()


def _a100_forward_crossover(threads, work, batch):
    # A warm single-design call can reuse the native result. At 16 workers,
    # native batch parallelism kept the measured forward sweeps competitive.
    if batch == 1 or threads >= 16:
        return float("inf")
    # Small optical systems need more designs to amortize GPU dispatch.
    if work.signal <= 64 and batch < 8 * threads:
        return float("inf")
    return 800_000 * threads / 16


def _gpu_crossover(kind, threads, work, batch, *, gradient, sensitivity):
    # Calibrated with compensated refinement on Galvani.
    kind = kind.lower()
    a100 = "a100" in kind
    rtx2080 = "2080 ti" in kind or "2080ti" in kind
    if rtx2080 and threads >= 8:
        # The GPU can still win one long noise-gradient sweep. The CPU gains
        # batch parallelism as soon as there are multiple designs.
        if gradient and not sensitivity and batch == 1:
            return 600_000
        return float("inf")
    if a100 and not gradient:
        return _a100_forward_crossover(threads, work, batch)
    if a100 and threads >= 16 and sensitivity and batch > 1:
        # Native sensitivity fuses the solve and adjoint.
        return float("inf")
    if sensitivity and a100:
        if batch == 1:
            return max(650_000, 2_500 * work.signal)
        return max(6_000_000, 200 * work.signal**2) * threads / 16
    fast_fp64 = any(name in kind for name in ("a100", "h100", "h200", "mi2", "mi3", "b100", "b200", "v100"))
    if batch < 8 and (rtx2080 or fast_fp64):
        # A long sweep can expose parallel work even for a single design.
        return max(200_000, (320 if fast_fp64 else 450) * work.signal)
    if fast_fp64:
        return (800_000 if a100 else 650_000) * threads / 16
    return 2_600_000 * threads / 16


def choose(work, batch, *, native, gradient, sensitivity):
    """Return the GPU device for a concrete solve, or None for the CPU."""
    if _profile.gpu_device() is not None:
        return _profile.gpu_device()
    if _profile.device() in ("cpu", "metal") or not batch:
        return None
    if not _profile.automatic_device():
        if native:
            return None
        return next(iter(gpu_devices()), None)
    load = batch * work.operations
    if native and load < 200_000:
        return None
    devices = gpu_devices()
    if not devices:
        return None
    threads = _hardware.threads()
    eligible = [
        d
        for d in devices
        if not native
        or load >= _gpu_crossover(d.device_kind, threads, work, batch, gradient=gradient, sensitivity=sensitivity)
    ]
    if not eligible:
        return None
    if len(eligible) == 1:
        return eligible[0]
    from ._accelerator import memory

    return max(eligible, key=lambda d: memory(d)[1] or 0)


def cpu_chunk(work, batch, *, full_outputs=False, gradient=False):
    override = _hardware.chunk_size()
    if batch <= 1:
        return max(batch, 1)
    if override is not None:
        return min(batch, override)
    available = _hardware.available_ram()
    if available is None:
        return batch
    # The kernel bounds retained factorization state separately. Budget for
    # public outputs, the cotangents, and the chunk being copied into place.
    budget = int(available * 0.65) - 32 * _MIB
    output = max(work.output_bytes, 1)
    if full_outputs:
        budget -= batch * output * (2 if gradient else 1)
        if budget <= 0:
            raise MemoryError("The requested optical outputs and cotangents exceed available RAM")
    return max(1, min(batch, budget // (output * (4 if gradient else 2))))


def record(device, batch, chunk, work=None, *, engine="jax"):
    if engine == "native" and _profile.device() == "metal":
        engine = "metal"
    _last.set(
        {
            "device": "gpu" if device is not None else "metal" if engine == "metal" else "cpu",
            "engine": engine,
            "gpu_id": None if device is None else device.id,
            "batch": batch,
            "chunk_size": chunk,
            "sweep_points": None if work is None else work.rows,
            "threads": min(_hardware.threads(), _hardware.cpu().logical) if engine in ("native", "metal") else None,
        }
    )


def info():
    """Print and return detected hardware, current overrides and the last concrete decision.

    JAX remains unloaded unless an accelerator may be usable for a solve.
    """
    from ._accelerator import memory

    cpu = _hardware.cpu()
    gpus = []
    # Detection here is informational and must not initialize JAX.
    for device in gpu_devices() if _lazy.loaded() else ():
        total, available = memory(device)
        gpus.append({"id": device.id, "name": device.device_kind, "total_bytes": total, "available_bytes": available})
    if _profile.device() == "metal":
        from .metal.bridge import device_name

        # The default Apple GPU uses system RAM and has no JAX device id.
        gpus = [
            {
                "id": None,
                "name": device_name(),
                "total_bytes": _hardware.total_ram(),
                "available_bytes": _hardware.available_ram(),
            }
        ]
    report = {
        "profile": _profile.profile(),
        "device": _profile.device(),
        "threads": _hardware.threads(),
        "chunk_size": _hardware.chunk_size() or "auto",
        "logical_cpus": cpu.logical,
        "physical_cores": cpu.physical,
        "performance_cores": cpu.performance,
        "cpu_quota": cpu.quota,
        "ram_bytes": _hardware.total_ram(),
        "available_ram_bytes": _hardware.available_ram(),
        "gpu_count": len(gpus) if gpus or _lazy.loaded() or not _accelerator_possible() else None,
        "gpus": gpus,
        "last_call": _last.get(),
    }
    for key, value in report.items():
        print(f"{key}: {value}")
    return report
