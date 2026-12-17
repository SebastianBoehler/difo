"""Optional C++ kernel for the fused CPU engine."""

from __future__ import annotations

import ctypes as C
import functools
import logging
import math
import os
import platform
import sys
import weakref
from pathlib import Path

import numpy as np

from . import _hardware
from ._native_plan import Plan

logger = logging.getLogger(__name__)

_Ptr = C.c_void_p
_Int = C.c_int32
_ABI_MAJOR = 2


class _DifoStats(C.Structure):
    _fields_ = [
        ("forward_calls", C.c_uint64),
        ("backward_calls", C.c_uint64),
        ("sensitivity_calls", C.c_uint64),
        ("carrier_refinements", C.c_uint64),
        ("signal_refinements", C.c_uint64),
        ("dense_fallbacks", C.c_uint64),
        ("phase_entries_ns", C.c_uint64),
        ("phase_factor_ns", C.c_uint64),
        ("phase_solve_ns", C.c_uint64),
        ("phase_noise_ns", C.c_uint64),
        ("phase_adjoint_ns", C.c_uint64),
        ("last_workers", _Int),
        ("reserved", _Int),
    ]


class _Buffer(C.Structure):
    _fields_ = [("data", _Ptr), ("size", C.c_size_t)]


class _Program(C.Structure):
    _fields_ = [("code", _Buffer), ("outputs", _Int * 4)]


class _Entries(C.Structure):
    _fields_ = [("evaluations", _Buffer), ("inputs", _Buffer), ("bindings", _Buffer), ("width", _Int)]


_BUFFER_NAMES = (
    "cci",
    "sci",
    "ccv",
    "scv",
    "cpos",
    "spos",
    "npos",
    "cbase",
    "sbase",
    "nbase",
    "selectors",
    "placements",
    "phases",
)


class _Spec(C.Structure):
    _fields_ = [
        *[(name, _Int) for name in ("parameters", "nc", "ns", "nd", "nc_rows", "ns_rows")],
        ("noise_scale", C.c_double),
        ("programs", _Buffer),
        *[(name, _Entries) for name in ("car", "sig", "noi")],
        *[(name, _Buffer) for name in _BUFFER_NAMES],
    ]


def _require_native() -> bool:
    return os.environ.get("DIFO_REQUIRE_NATIVE", "").strip().lower() in {"1", "true", "yes", "on"}


@functools.cache
def _library_cached():
    system = sys.platform
    extension = {"darwin": "dylib", "linux": "so"}.get(system)
    if extension is None:
        return None, f"unsupported native platform {system}"
    name = f"_native_kernel-{system}-{platform.machine().lower()}.{extension}"
    path = Path(__file__).with_name(name)
    try:
        if not path.is_file():
            reason = f"native kernel {path.name} is missing"
            logger.debug("Native kernel unavailable: %s", reason)
            return None, reason
        return _bind(path), ""
    except (OSError, AttributeError, RuntimeError) as exc:
        logger.debug("Native kernel unavailable: %s", exc)
        return None, str(exc)


def _library():
    lib, reason = _library_cached()
    if lib is None and _require_native():
        raise RuntimeError(f"DIFO_REQUIRE_NATIVE=1 is set, but native kernel could not be loaded: {reason}")
    return lib


def _bind(path):
    lib = C.CDLL(str(path))
    lib.difo_abi_version.argtypes = []
    lib.difo_abi_version.restype = C.c_uint64
    expected = (_ABI_MAJOR << 32) | C.sizeof(_Spec)
    actual = lib.difo_abi_version()
    if actual != expected:
        raise RuntimeError(f"difo native ABI mismatch: kernel={actual:#x}, Python={expected:#x}")
    lib.difo_create.argtypes = [C.POINTER(_Spec)]
    lib.difo_create.restype = _Ptr
    lib.difo_destroy.argtypes = [_Ptr]
    lib.difo_destroy.restype = None
    lib.difo_error.argtypes = []
    lib.difo_error.restype = C.c_char_p
    lib.difo_last_stats.argtypes = [_Ptr, C.POINTER(_DifoStats)]
    lib.difo_last_stats.restype = C.c_int
    lib.difo_run_forward.argtypes = [_Ptr, _Int, C.c_bool, *([_Ptr] * 4), C.c_bool, C.c_bool]
    lib.difo_run_forward.restype = C.c_int
    lib.difo_run_backward.argtypes = [_Ptr, _Int, C.c_bool, *([_Ptr] * 5), C.c_bool]
    lib.difo_run_backward.restype = C.c_int
    lib.difo_sensitivity.argtypes = [_Ptr, _Int, C.c_bool, _Ptr, _Int, _Int, _Int, _Ptr, _Ptr]
    lib.difo_sensitivity.restype = C.c_int
    lib.difo_set_worker_limit.argtypes = [_Int]
    lib.difo_set_worker_limit.restype = None
    return lib


def available():
    return _library() is not None


def supports(a):
    nc_rows = np.shape(a["carrier_changing_values"])[1]
    ns_rows = np.shape(a["signal_changing_values"])[1]
    nc, ns = np.shape(a["carrier_matrix"])[0], np.shape(a["signal_matrix"])[0]
    selection = np.shape(a["noise_selection_vectors"])
    return (
        min(nc_rows, ns_rows) == 1
        and 0 < nc <= ns // 2
        and ns * (ns + 1) <= np.iinfo(np.int32).max
        and len(selection) == 3
        and selection[1:] == (1, ns)
    )


def _make_context(lib, plan):
    held = []

    def buffer(source, dtype):
        array = np.ascontiguousarray(source, dtype=dtype)
        held.append(array)
        return _Buffer(array.ctypes.data, array.size)

    def entries(evaluations, inputs, bindings, width):
        return _Entries(*(buffer(a, np.int32) for a in (evaluations, inputs, bindings)), width)

    programs = (_Program * len(plan.programs))(
        *(_Program(buffer(code, code.dtype), (_Int * 4)(*outputs)) for _, code, outputs in plan.programs.values())
    )
    ints = frozenset(("cci", "sci", "cpos", "spos", "npos", "placements", "phases"))
    buffers = (buffer(getattr(plan, name), np.int32 if name in ints else np.complex128) for name in _BUFFER_NAMES)
    spec = _Spec(
        plan.parameters,
        plan.nc,
        plan.ns,
        plan.nd,
        plan.nc_rows,
        plan.ns_rows,
        plan.noise_scale,
        _Buffer(C.addressof(programs), len(programs)),
        entries(*plan.car),
        entries(*plan.sig),
        entries(*plan.noi),
        *buffers,
    )
    handle = lib.difo_create(C.byref(spec))
    if not handle:
        raise RuntimeError(lib.difo_error().decode())
    return handle


class Context:
    def __init__(self, arrays):
        self.lib = _library()
        plan = Plan(arrays)
        self.nc, self.ns, self.D = plan.nc, plan.ns, plan.nd
        self.carrier_rows = plan.nc_rows
        self.R = max(plan.nc_rows, plan.ns_rows)
        self.parameters = plan.parameters
        self.complex_sweep = bool(np.any(plan.ccv.imag != 0) or np.any(plan.scv.imag != 0))
        self.shapes = ((self.nc, self.carrier_rows), (self.ns, self.R), (self.D, self.R))
        self.handle = _make_context(self.lib, plan)
        weakref.finalize(self, self.lib.difo_destroy, self.handle)

    def _parameters(self, p):
        p = np.asarray(p)
        if not p.ndim or p.shape[-1] != self.parameters:
            raise ValueError(f"Expected {self.parameters} optical parameters, got shape {p.shape}")
        batch = math.prod(p.shape[:-1])
        if batch > np.iinfo(np.int32).max:
            raise ValueError("Optical parameter batch exceeds the native kernel's index range")
        # A single design can also run across several frequency workers.
        self.lib.difo_set_worker_limit(_hardware.threads())
        cx = bool(np.iscomplexobj(p) or self.complex_sweep)
        return p, np.ascontiguousarray(p, dtype=np.complex128), batch, cx

    def forward(self, p0, *, retain=False, bounded=False):
        p, params, batch, cx = self._parameters(p0)
        outputs = tuple(
            np.empty(p.shape[:-1] + shape, dtype=dtype)
            for shape, dtype in zip(self.shapes, (np.complex128, np.complex128, np.float64))
        )
        buffers = (a.ctypes.data for a in outputs)
        if self.lib.difo_run_forward(self.handle, batch, cx, params.ctypes.data, *buffers, retain, bounded):
            raise RuntimeError(self.lib.difo_error().decode())
        return outputs

    def backward(self, p0, ct_c, ct_sig, ct_noise, *, bounded=False):
        p, params, batch, cx = self._parameters(p0)
        cts = (
            np.ascontiguousarray(ct_c, dtype=np.complex128),
            np.ascontiguousarray(ct_sig, dtype=np.complex128),
            np.ascontiguousarray(ct_noise, dtype=np.float64).reshape(p.shape[:-1] + self.shapes[2]),
        )
        for ct, shape in zip(cts[:2], self.shapes[:2]):
            if ct.shape != p.shape[:-1] + shape:
                raise ValueError(f"Expected optical cotangent shape {p.shape[:-1] + shape}, got {ct.shape}")
        grad = np.empty(params.shape, dtype=np.complex128)
        if self.lib.difo_run_backward(
            self.handle,
            batch,
            cx,
            params.ctypes.data,
            *(a.ctypes.data for a in cts),
            grad.ctypes.data,
            bounded,
        ):
            raise RuntimeError(self.lib.difo_error().decode())
        return (
            grad.astype(p.dtype, copy=False) if np.iscomplexobj(p) else np.ascontiguousarray(grad.real, dtype=p.dtype)
        )

    def sensitivity(self, p0, first, second, detector):
        p, params, batch, cx = self._parameters(p0)
        values = np.empty(p.shape[:-1], dtype=np.float64)
        grad = np.empty(p.shape, dtype=np.complex128)
        if self.lib.difo_sensitivity(
            self.handle,
            batch,
            cx,
            params.ctypes.data,
            first,
            second,
            detector,
            values.ctypes.data,
            grad.ctypes.data,
        ):
            raise RuntimeError(self.lib.difo_error().decode())
        return values, grad

    def last_stats(self):
        stats = _DifoStats()
        if self.lib.difo_last_stats(self.handle, C.byref(stats)):
            raise RuntimeError(self.lib.difo_error().decode())
        return {name: int(getattr(stats, name)) for name, _ in _DifoStats._fields_ if name != "reserved"}
