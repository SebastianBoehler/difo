"""Refined Metal sparse forward and adjoint solves for bounded UIFO designs."""

import ctypes as C
import functools
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Lock

import jax
import numpy as np

from difo import _hardware, _native
from difo._fused_jax import _parameter_row
from difo.utils import calculate_powers, calculate_sensitivities

from .detector import AlignedReadout, cancellation
from .screen import check, library, sweep_plan, validate_problem

_BATCH = 32
_GROUP_SIZE = 6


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
        self.plan = plan = sweep_plan(arrays)
        source = Path(__file__).with_name("solve.metal").read_bytes()
        self.model = _native._make_context(self.lib, plan)
        weakref.finalize(self, self.lib.difo_destroy, self.model)
        self.handle = C.c_void_p()
        self.ports = np.asarray(ports, dtype=np.int32)
        if self.ports.ndim != 1 or len(self.ports) not in (1, 2) or np.any((self.ports < 0) | (self.ports >= plan.nc)):
            raise ValueError("Invalid readout ports")
        slots = np.concatenate((self.ports, self.ports + plan.nc))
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
        other.stats = np.zeros(2)
        return other

    def run(self, batch, p=None, cts=None, *, retain=False):
        a = self.plan
        shapes = [(batch, a.nc, 1), (batch, 2 * len(self.ports), 50), (batch, 50)]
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


class Precise:
    """Reusable solver. All input and output derivatives use bounded coordinates."""

    def __init__(self, problem):
        p = problem
        validate_problem(p)
        self.n_params = p.n_params
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=3 * (_BATCH // _GROUP_SIZE))
        arrays = (p._q_arrays, p._ampl_arrays, p._freq_arrays)
        metadata = (p._q_metadata, p._ampl_metadata, p._freq_metadata)

        sweeps = [_Sweep(a, i == 0, metadata[i][0][: 2 if p._homodyne else 1]) for i, a in enumerate(arrays)]
        self.groups = [sweeps]

        def parameters(x):
            return tuple(_parameter_row(x, a) for a in arrays)

        def pull(x, bars):
            _, back = jax.vjp(parameters, x)
            return back(bars)[0]

        def score(carrier, setups):
            sens = calculate_sensitivities(
                setups, p._sensitivity_function, p._frequencies, p._homodyne, p._signal_floor
            )
            powers = calculate_powers(carrier, *p._q_metadata)
            loss, penalty, violations = p._calculate_loss(sens, p._target_sensitivities, powers)
            return loss + penalty, p._build_aux(powers, loss, penalty, violations)

        self.aligned = AlignedReadout(arrays, sweeps, score)
        self.floor = p._signal_floor
        self.frequencies = np.asarray(p._frequencies).reshape(-1)

        def objective(results):
            setups = [
                (c[s.ports], signal, noise, np.arange(len(s.ports)))
                for (c, signal, noise), s in zip(results, sweeps, strict=True)
            ]
            return score(results[0][0], setups)

        self.parameters = jax.jit(jax.vmap(parameters))
        self.pull = jax.jit(jax.vmap(pull))
        self.score = jax.jit(jax.vmap(objective))
        self.differentiate = jax.jit(jax.vmap(jax.value_and_grad(objective, has_aux=True)))

    def _modulations(self, groups, rows, reverse, *, retain=False):
        jobs = []
        rows = jax.device_get(rows)
        for sweeps, start, end in groups:
            for sweep, row in zip(sweeps, rows, strict=True):
                if reverse:
                    cts = tuple(v[start:end] for v in row)
                    jobs.append(self.pool.submit(sweep.run, end - start, cts=cts))
                else:
                    jobs.append(self.pool.submit(sweep.run, end - start, p=row[start:end], retain=retain))
        wait(jobs)
        results = tuple(j.result() for j in jobs)
        if len(groups) == 1:
            return results
        width = len(rows)
        chunks = (results[i : i + width] for i in range(0, len(results), width))
        return jax.tree.map(lambda *arrays: np.concatenate(arrays), *chunks)

    def _groups(self, n):
        # Overlap CPU assembly and adjoints with other groups' GPU solves.
        # Each group owns its factors through reverse. Avoid tiny dispatches.
        count = max(1, n // _GROUP_SIZE)
        while len(self.groups) < count:
            self.groups.append([s.replica() for s in self.groups[0]])
        return [(self.groups[i], n * i // count, n * (i + 1) // count) for i in range(count)]

    def _account(self, groups):
        # A reverse call reports the accumulated time and dispatches since forward.
        for sweeps, _, _ in groups:
            self.gpu_seconds += sum(s.stats[0] for s in sweeps)
            self.dispatches += int(sum(s.stats[1] for s in sweeps))

    def _aligned(self, x, grad, rows, fields, starts):
        # Preserve the caller's full JAX batch shape. Only the last chunk still
        # owns its factors. Rebuild earlier ones on Metal, one modulation at a
        # time, so retained factor storage stays bounded at 32 designs.
        def reverse(index, ct):
            parts = [None] * len(starts)
            for start in reversed(starts):
                stop = min(start + _BATCH, len(x))
                selected = [([g[index]], a, b) for g, a, b in self._groups(stop - start)]
                if start != starts[-1]:
                    self._modulations(selected, (rows[index][start:stop],), False, retain=True)
                sliced = tuple(v[start:stop] for v in ct)
                parts[start // _BATCH] = self._modulations(selected, (sliced,), True)[0]
                self._account(selected)
            return parts[0] if len(parts) == 1 else np.concatenate(parts)

        forward = fields[0] if len(fields) == 1 else jax.tree.map(lambda *a: np.concatenate(a), *fields)
        return self.aligned(x, grad, rows, forward, reverse)

    def _run(self, x, grad):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.n_params or not len(x) or np.iscomplexobj(x) or not np.isfinite(x).all():
            raise ValueError(f"Expected finite bounded designs with {self.n_params} parameters")
        x = np.ascontiguousarray(x, dtype=np.float64)
        self.gpu_seconds = 0.0
        self.dispatches = 0
        rows = jax.device_get(self.parameters(x))
        starts = list(range(0, len(x), _BATCH))
        # Process a single-group tail first. When cancellation forces replay,
        # we can reuse a full chunk's factors instead of the tail's factors.
        if grad and len(starts) > 1 and 0 < len(x) % _BATCH < 2 * _GROUP_SIZE:
            starts.insert(0, starts.pop())
        fields = [None] * len(starts)
        parts = [None] * len(starts)
        aligned = False
        for start in starts:
            stop = min(start + _BATCH, len(x))
            groups = self._groups(stop - start)
            params = tuple(r[start:stop] for r in rows)
            retain = grad and (not aligned or start == starts[-1])
            forward = self._modulations(groups, params, False, retain=retain)
            fields[start // _BATCH] = forward
            aligned = aligned or cancellation(forward, self.groups[0], self.floor, self.frequencies)
            if not aligned:
                if grad:
                    value_aux, cts = self.differentiate(forward)
                    bars = self._modulations(groups, cts, True)
                    part = value_aux, self.pull(x[start:stop], bars)
                else:
                    part = self.score(forward)
                parts[start // _BATCH] = jax.device_get(part)
            if not (aligned and grad and start == starts[-1]):
                self._account(groups)
        if aligned:
            result = self._aligned(x, grad, rows, fields, starts)
        else:
            result = parts[0] if len(parts) == 1 else jax.tree.map(lambda *a: np.concatenate(a), *parts)
        if not all(np.isfinite(v).all() for v in jax.tree.leaves(result)):
            raise FloatingPointError("Nonfinite refined output")
        return result

    def __call__(self, x):
        with self.lock:
            return self._run(x, False)

    def value_and_grad(self, x):
        (value, _), gradient = self.value_and_grad_aux(x)
        return value, gradient

    def value_and_grad_aux(self, x):
        with self.lock:
            return self._run(x, True)
