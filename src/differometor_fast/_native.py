"""Optional C++ kernel for the fused CPU engine."""

from __future__ import annotations

import ctypes as C
import functools
import logging
import math
import platform
import sys
import weakref
from pathlib import Path

import numpy as np

from ._native_plan import Plan

logger = logging.getLogger(__name__)

_Ptr = C.c_void_p
_Int = C.c_int32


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


@functools.cache
def _library():
    system = sys.platform
    extension = {"darwin": "dylib", "linux": "so"}.get(system)
    if extension is None:
        return None
    name = f"_native_kernel-{system}-{platform.machine().lower()}.{extension}"
    path = Path(__file__).with_name(name)
    try:
        if not path.is_file():
            logger.debug("Native kernel unavailable: %s is missing", path.name)
            return None
        return _bind(path)
    except (OSError, AttributeError) as exc:
        logger.debug("Native kernel unavailable: %s", exc)
        return None


def _bind(path):
    lib = C.CDLL(str(path))
    lib.dff_create.argtypes = [C.POINTER(_Spec)]
    lib.dff_create.restype = _Ptr
    lib.dff_destroy.argtypes = [_Ptr]
    lib.dff_destroy.restype = None
    lib.dff_error.argtypes = []
    lib.dff_error.restype = C.c_char_p
    for forward in (lib.dff_forward, lib.dff_forward_cached):
        forward.argtypes = [_Ptr, _Int, C.c_bool, *([_Ptr] * 4)]
        forward.restype = C.c_int
    lib.dff_backward.argtypes = [_Ptr, _Int, C.c_bool, *([_Ptr] * 5)]
    lib.dff_backward.restype = C.c_int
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
    handle = lib.dff_create(C.byref(spec))
    if not handle:
        raise RuntimeError(lib.dff_error().decode())
    return handle


class Context:
    def __init__(self, arrays):
        self.lib = _library()
        plan = Plan(arrays)
        self.nc, self.ns, self.D = plan.nc, plan.ns, plan.nd
        self.carrier_rows = plan.nc_rows
        self.R = max(plan.nc_rows, plan.ns_rows)
        self.parameters = plan.parameters
        self.shapes = ((self.nc, self.carrier_rows), (self.ns, self.R), (self.D, self.R))
        self.handle = _make_context(self.lib, plan)
        weakref.finalize(self, self.lib.dff_destroy, self.handle)

    def _parameters(self, p):
        p = np.asarray(p)
        if not p.ndim or p.shape[-1] != self.parameters:
            raise ValueError(f"Expected {self.parameters} optical parameters, got shape {p.shape}")
        batch = math.prod(p.shape[:-1])
        if batch > np.iinfo(np.int32).max:
            raise ValueError("Optical parameter batch exceeds the native kernel's index range")
        return p, np.ascontiguousarray(p, dtype=np.complex128), batch

    def forward(self, p0, *, retain=False):
        p, params, batch = self._parameters(p0)
        outputs = tuple(
            np.empty(p.shape[:-1] + shape, dtype=dtype)
            for shape, dtype in zip(self.shapes, (np.complex128, np.complex128, np.float64))
        )
        forward = self.lib.dff_forward_cached if retain else self.lib.dff_forward
        if forward(
            self.handle, batch, np.iscomplexobj(p), params.ctypes.data, *(a.ctypes.data for a in outputs)
        ):
            raise RuntimeError(self.lib.dff_error().decode())
        return outputs

    def backward(self, p0, ct_c, ct_sig, ct_noise):
        p, params, batch = self._parameters(p0)
        cts = (
            np.ascontiguousarray(ct_c, dtype=np.complex128),
            np.ascontiguousarray(ct_sig, dtype=np.complex128),
            np.ascontiguousarray(ct_noise, dtype=np.float64).reshape(p.shape[:-1] + self.shapes[2]),
        )
        for ct, shape in zip(cts[:2], self.shapes[:2]):
            if ct.shape != p.shape[:-1] + shape:
                raise ValueError(f"Expected optical cotangent shape {p.shape[:-1] + shape}, got {ct.shape}")
        grad = np.empty(params.shape, dtype=np.complex128)
        if self.lib.dff_backward(
            self.handle, batch, np.iscomplexobj(p), params.ctypes.data, *(a.ctypes.data for a in cts), grad.ctypes.data
        ):
            raise RuntimeError(self.lib.dff_error().decode())
        return (
            grad.astype(p.dtype, copy=False) if np.iscomplexobj(p) else np.ascontiguousarray(grad.real, dtype=p.dtype)
        )
