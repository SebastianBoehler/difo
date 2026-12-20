"""Approximate Metal forward screening. The objective and gradients remain CPU authoritative."""

import ctypes as C
import functools
import platform
import sys
import weakref
from pathlib import Path
from threading import Lock

import jax
import numpy as np

from difo import _hardware, _native
from difo._fused_jax import _parameter_row
from difo._native_plan import Plan
from difo.grids import DEFAULT_GRID, identify_grid
from difo.uifo import check_problem_scope
from difo.utils import calculate_powers

from .shader import shader


@functools.cache
def library():
    if sys.platform != "darwin" or platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0]) < 15:
        raise RuntimeError("difo.metal requires Apple Silicon and macOS 15 or newer")
    path = Path(__file__).with_name("_metal.dylib")
    if not path.is_file():
        raise RuntimeError("Metal bridge missing. Install the Apple Silicon wheel or run bash scripts/metal/build.sh")
    lib = _native._bind(path)
    ptr = C.c_void_p
    lib.screen_create.argtypes = [ptr, C.c_char_p, C.c_bool, C.POINTER(ptr)]
    lib.screen_run_three.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr]
    lib.screen_create.restype = lib.screen_run_three.restype = C.c_char_p
    lib.screen_destroy.argtypes = [ptr]
    lib.screen_destroy.restype = None
    return lib


def check(error):
    if error:
        raise RuntimeError(error.decode())


def sweep_plan(arrays):
    plan = Plan(arrays)
    if plan.nd != 1 or plan.nc_rows != 1 or plan.ns_rows != 50 or np.any(plan.noi[0][:, 3]):
        raise ValueError("Expected a single readout, 50 frequencies and static noise")
    return plan


class Sweep:
    def __init__(self, arrays, detectors, quantum):
        self.lib = library()
        plan = self.plan = sweep_plan(arrays)
        source = shader(plan, detectors, quantum)
        self.model = _native._make_context(self.lib, plan)
        weakref.finalize(self, self.lib.difo_destroy, self.model)
        self.handle = C.c_void_p()
        check(self.lib.screen_create(self.model, source.encode(), quantum, C.byref(self.handle)))
        weakref.finalize(self, self.lib.screen_destroy, self.handle)


class Screen:
    """Rank broad initial populations. Use shortlist() for CPU-rescored results."""

    def __init__(self, problem):
        p = problem
        validate_problem(p)
        self.reference = jax.jit(jax.vmap(p.objective_function))
        self.n_params = p.n_params
        self.lock = Lock()
        self.seconds = np.zeros((3, 2))
        arrays = (p._q_arrays, p._ampl_arrays, p._freq_arrays)
        metadata = (p._q_metadata, p._ampl_metadata, p._freq_metadata)
        self.sweeps = [
            Sweep(a, m[0][: 2 if p._homodyne else 1], i == 0)
            for i, (a, m) in enumerate(zip(arrays, metadata, strict=True))
        ]

        def parameters(x):
            return tuple(_parameter_row(x, a) for a in arrays)

        def score(carrier, signals, noise):
            powers = calculate_powers(carrier, *p._q_metadata)
            sens = p._sensitivity_function([noise], list(signals), p._frequencies)
            loss, penalty, violations = p._calculate_loss(sens, p._target_sensitivities, powers)
            return loss + penalty, loss, violations

        self.parameters = jax.jit(jax.vmap(parameters))
        self.score = jax.jit(jax.vmap(score))
        self.floor = p._signal_floor

    def __call__(self, x):
        """Return approximate (objective, sensitivity loss, violations) in bounded coordinates."""
        x = np.asarray(x, order="C")
        if x.ndim != 2 or x.shape[1] != self.n_params or not 1 <= len(x) <= 256:
            raise ValueError(f"Expected 1 to 256 bounded designs with {self.n_params} parameters")
        if np.iscomplexobj(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite real parameters")
        rows = [np.ascontiguousarray(p, dtype=np.complex128) for p in self.parameters(x)]
        for row, sweep in zip(rows, self.sweeps, strict=True):
            if row.shape != (len(x), sweep.plan.parameters):
                raise ValueError("Unexpected parameter row shape")
        pointers = C.c_void_p * 3
        handles = pointers(*(s.handle for s in self.sweeps))
        inputs = pointers(*(r.ctypes.data for r in rows))
        carrier = np.empty((len(x), self.sweeps[0].plan.nc, 1), np.complex128)
        out = np.empty((3, len(x), 50, 2), np.float32)
        with self.lock:
            lib = library()
            lib.difo_set_worker_limit(_hardware.threads())
            check(
                lib.screen_run_three(
                    handles, len(x), inputs, carrier.ctypes.data, out.ctypes.data, self.seconds.ctypes.data
                )
            )
        signals = out[:, :, :, 0].transpose(1, 0, 2).astype(np.float64)
        power = out[0, :, :, 1].astype(np.float64)
        invalid = ~np.isfinite(signals).all(axis=(1, 2)) | ~np.isfinite(power).all(axis=1) | (power < 0).any(axis=1)
        if invalid.any():
            raise FloatingPointError(f"Invalid Metal readout in designs {np.flatnonzero(invalid).tolist()}")
        noise = np.sqrt(2 * self.sweeps[0].plan.noise_scale * power)
        scores = jax.block_until_ready(self.score(carrier, np.maximum(signals, self.floor), noise))
        if not all(np.isfinite(v).all() for v in scores):
            raise FloatingPointError("Nonfinite Metal screening score")
        return scores

    def shortlist(self, x, count):
        """Re-evaluate the best count candidates on CPU. Return original indices and CPU scores."""
        if not 1 <= count <= len(x):
            raise ValueError("Invalid shortlist size")
        estimates, _, _ = self(x)
        indices = np.argsort(estimates)[:count]
        values = np.asarray(self.reference(np.asarray(x)[indices]))
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite CPU score")
        order = np.argsort(values)
        return indices[order], values[order]


def validate_problem(p):
    check_problem_scope(p, kind="root")
    if identify_grid(p._frequencies) != DEFAULT_GRID:
        raise ValueError("Metal is limited to dfbench broadband")
    if jax.default_backend() != "cpu" or not _native.available():
        raise RuntimeError("Metal needs JAX CPU and the native reference kernel")
