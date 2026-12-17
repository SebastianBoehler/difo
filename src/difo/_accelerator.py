"""JAX device execution and memory bounds for concrete optical batches."""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from time import monotonic

import numpy as np

from . import _hardware
from ._lazy import jax
from ._lru import LRU, frozen

_PROGRAMS = LRU(16)
_MIB = 1024**2


@lru_cache(maxsize=2)
def _nvidia_smi(_interval):
    try:
        report = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return tuple(tuple(field.strip() for field in line.split(",")) for line in report.splitlines())
    except (OSError, subprocess.SubprocessError):
        return ()


def memory(device):
    try:
        stats = device.memory_stats() or {}
    except (AttributeError, RuntimeError, NotImplementedError):
        stats = {}
    limit = stats.get("bytes_limit")
    used = stats.get("bytes_in_use", 0)
    available = max(0, limit - used) if limit is not None else None
    total = limit
    if any(v in device.device_kind.lower() for v in ("nvidia", "tesla", "geforce", "quadro")):
        local_id = device.local_hardware_id
        visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible = visibility.split(",") if visibility is not None else None
        identifier = visible[local_id] if visible is not None and local_id < len(visible) else str(local_id)
        for index, uuid, size, free in _nvidia_smi(int(monotonic() / 2)):
            if (identifier == index or uuid.startswith(identifier)) and size.isdecimal() and free.isdecimal():
                total = int(size) * _MIB
                reserved = max(0, stats.get("pool_bytes", 0) - used)
                free = int(free) * _MIB + reserved
                available = min(free, available) if available is not None else free
                break
    return total, available


def _used_bytes(compiled):
    try:
        stats = compiled.memory_analysis()
    except (RuntimeError, NotImplementedError):
        return None
    if stats is None:
        return None
    return max(
        1,
        stats.temp_size_in_bytes
        + stats.argument_size_in_bytes
        + stats.output_size_in_bytes
        - stats.alias_size_in_bytes,
    )


class Program:
    def __init__(self, device, arrays, mode):
        from .simulate import fast_simulate

        self.device = device
        self.sharding = jax.sharding.SingleDeviceSharding(device)
        self.compiled = LRU(8)
        self.limits = LRU(8)

        def solve(x):
            return fast_simulate(optimized_parameters=x, **arrays)

        if isinstance(mode, tuple):
            from ._jax_sensitivity import sensitivity

            function = sensitivity(solve, *mode)
        elif mode == "gradient":

            def function(x):
                return jax.value_and_grad(lambda p: jax.numpy.log(solve(p)[2]).mean())(x)
        elif mode == "pullback":

            def function(x, *cts):
                return jax.vjp(solve, x)[1](cts)[0]
        else:
            function = solve
        self.jitted = jax.jit(jax.vmap(function), in_shardings=self.sharding)

    def compile(self, size, inputs):
        key = (size, self.signature(inputs))
        hit = self.compiled.get(key)
        if hit is None:
            args = [jax.ShapeDtypeStruct((size, *v.shape[1:]), v.dtype, sharding=self.sharding) for v in inputs]
            compiled = self.jitted.lower(*args).compile()
            hit = compiled, _used_bytes(compiled)
            self.compiled[key] = hit
        return hit

    def chunk(self, inputs):
        batch = len(inputs[0])
        override = _hardware.chunk_size()
        if override is not None:
            size = min(batch, override)
            return size, self.compile(size, inputs)[0]
        total, available = memory(self.device)
        # XLA reports live buffer sizes. BFC also needs space for separate
        # allocation regions and library workspaces outside those buffers.
        fraction = 0.45 if total is not None and total < 16 * 1024 * _MIB else 0.60
        budget = None if available is None else int(available * fraction)
        probe = min(batch, 4)
        compiled, usage = self.compile(probe, inputs)
        if usage is None or budget is None:
            # A device without memory telemetry can still stream one design at a time.
            return 1, self.compile(1, inputs)[0]
        size = max(1, min(batch, budget // max(1, (usage + probe - 1) // probe)))
        size = min(size, self.limits.get(self.signature(inputs)) or batch)
        if size < batch:
            size = 1 << (size.bit_length() - 1)
        while True:
            compiled, usage = self.compile(size, inputs)
            if usage is not None and usage <= budget:
                return size, compiled
            if size == 1:
                break
            size //= 2
        raise MemoryError(f"One optical design exceeds the GPU memory budget ({budget} bytes available)")

    @staticmethod
    def signature(inputs):
        return tuple((v.shape[1:], v.dtype) for v in inputs)

    def shrink(self, error, size, inputs):
        if size <= 1 or _hardware.chunk_size() is not None:
            return None
        if not isinstance(error, jax.errors.JaxRuntimeError) or "RESOURCE_EXHAUSTED" not in str(error):
            return None
        size = max(1, size // 2)
        key = self.signature(inputs)
        self.limits[key] = min(size, self.limits.get(key) or size)
        return size, self.compile(size, inputs)[0]

    def run(self, compiled, size, inputs):
        valid = len(inputs[0])
        if valid < size:
            # Repeat a valid design so padded fields stay in the optical model's domain.
            inputs = [np.concatenate((v, np.repeat(v[-1:], size - valid, axis=0))) for v in inputs]
        result = compiled(*(jax.device_put(v, self.sharding) for v in inputs))
        return jax.tree.map(lambda v: np.asarray(v)[:valid], result)


def program(device, arrays, mode):
    geometry = {name: value for name, value in arrays.items() if name != "optimized_parameters"}
    key = (device, mode, tuple((name, id(value)) for name, value in sorted(geometry.items())))
    result = _PROGRAMS.get(key)
    if result is None:
        frozen(geometry.values())
        result = Program(device, geometry, mode)
        _PROGRAMS[key] = result
    return result
