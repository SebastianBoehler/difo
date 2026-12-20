"""Metal bridge and reusable sparse sweep plans. No JAX import required."""

import ctypes as C
import functools
import platform
import sys
import weakref
from pathlib import Path

import numpy as np

from difo import _hardware, _native
from difo._native_plan import Plan


@functools.cache
def library():
    if sys.platform != "darwin" or platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0]) < 15:
        raise RuntimeError("difo.metal requires Apple Silicon and macOS 15 or newer")
    path = Path(__file__).with_name("_metal.dylib")
    if not path.is_file():
        raise RuntimeError("Metal bridge missing. Install the Apple Silicon wheel or run bash scripts/metal/build.sh")
    lib = _native._bind(path)
    if not hasattr(lib, "difo_metal_abi_version") or lib.difo_metal_abi_version() != 2:
        raise RuntimeError("Incompatible Metal bridge. Reinstall difo or run bash scripts/metal/build.sh")
    ptr = C.c_void_p
    lib.screen_create.argtypes = [ptr, C.c_char_p, C.c_bool, C.POINTER(ptr)]
    lib.screen_run_three.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr]
    lib.screen_create.restype = lib.screen_run_three.restype = C.c_char_p
    lib.screen_destroy.argtypes = [ptr]
    lib.screen_destroy.restype = None
    return lib


@functools.cache
def device_name():
    name = library().difo_metal_device_name
    name.argtypes = []
    name.restype = C.c_char_p
    result = name()
    if not result:
        raise RuntimeError("No Apple GPU available for Metal")
    return result.decode()


def check(error):
    if error:
        raise RuntimeError(error.decode())


@functools.cache
def _bind():
    lib = library()
    ptr = C.c_void_p
    lib.precise_create.argtypes = [ptr, C.c_char_p, C.c_bool, ptr, C.c_int, C.POINTER(ptr)]
    lib.precise_replica.argtypes = [ptr, C.POINTER(ptr)]
    lib.precise_replica.restype = C.c_char_p
    lib.precise_batch.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr, C.c_bool, C.c_bool, ptr]
    lib.precise_create.restype = lib.precise_batch.restype = C.c_char_p
    lib.precise_destroy.argtypes = [ptr]
    lib.precise_destroy.restype = None
    return lib


class _Sweep:
    def __init__(self, arrays, quantum, ports):
        self.lib = _bind()
        self.plan = plan = Plan(arrays)
        if not _native.supports(arrays):
            raise ValueError("Metal expects a carrier or signal sweep with static optical dimensions")
        if ports is not None and (plan.nd != 1 or plan.nc_rows != 1):
            raise ValueError("Compact readout requires one detector and a frequency sweep")
        source = Path(__file__).with_name("solve.metal").read_bytes()
        self.model = _native._make_context(self.lib, plan)
        weakref.finalize(self, self.lib.difo_destroy, self.model)
        self.handle = C.c_void_p()
        if ports is None:
            self.ports = None
            slots = np.arange(plan.ns, dtype=np.int32)
        else:
            self.ports = np.ascontiguousarray(ports, dtype=np.int32)
            if (
                self.ports.ndim != 1
                or len(self.ports) not in (1, 2)
                or np.any((self.ports < 0) | (self.ports >= plan.nc))
            ):
                raise ValueError("Invalid readout ports")
            slots = np.concatenate((self.ports, self.ports + plan.nc))
        rows = max(plan.nc_rows, plan.ns_rows)
        noise = (rows,) if ports is not None else (plan.nd, rows)
        self.shapes = ((plan.nc, plan.nc_rows), (len(slots), rows), noise)
        check(self.lib.precise_create(self.model, source, quantum, slots.ctypes.data, len(slots), C.byref(self.handle)))
        weakref.finalize(self, self.lib.precise_destroy, self.handle)
        self.stats = np.zeros(2)

    def replica(self):
        other = object.__new__(_Sweep)
        other.owner = self  # Keep the native model alive until the last replica is released.
        other.lib, other.plan, other.ports = self.lib, self.plan, self.ports
        other.handle = C.c_void_p()
        check(self.lib.precise_replica(self.handle, C.byref(other.handle)))
        weakref.finalize(other, self.lib.precise_destroy, other.handle)
        other.shapes = self.shapes
        other.stats = np.zeros(2)
        return other

    def run(self, batch, p=None, cts=None, *, retain=False):
        a = self.plan
        shapes = [(batch, *shape) for shape in self.shapes]
        types = [np.complex128, np.complex128, np.float64]
        if cts is None:
            params = np.ascontiguousarray(p, dtype=np.complex128)
            buffers = [np.empty(s, t) for s, t in zip(shapes, types, strict=True)]
        else:
            params = np.empty((batch, a.parameters), np.complex128)
            buffers = [np.ascontiguousarray(c, dtype=t) for c, t in zip(cts, types, strict=True)]
        if params.shape != (batch, a.parameters) or [b.shape for b in buffers] != shapes:
            raise ValueError("Incompatible Metal solve buffers")
        self.lib.difo_set_worker_limit(_hardware.threads())
        check(
            self.lib.precise_batch(
                self.handle,
                batch,
                params.ctypes.data,
                *(v.ctypes.data for v in buffers),
                cts is not None,
                retain,
                self.stats.ctypes.data,
            )
        )
        return tuple(buffers) if cts is None else params
