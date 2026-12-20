"""Refined Metal sparse forward and adjoint solves for bounded UIFO designs."""

from concurrent.futures import ThreadPoolExecutor, wait
from threading import Lock

import jax
import numpy as np

from difo._fused_jax import _parameter_row
from difo.uifo import check_problem_scope
from difo.utils import calculate_powers, calculate_sensitivities

from .bridge import _Sweep
from .detector import AlignedReadout, cancellation

_BATCH = 32
_MAX_GROUPS = 5
_SHORT_TAIL = 12


class Precise:
    """Reusable solver. All input and output derivatives use bounded coordinates."""

    def __init__(self, problem, *, allow_unverified=False):
        p = problem
        check_problem_scope(p, allow_unverified=allow_unverified, kind="root")
        if jax.default_backend() != "cpu":
            raise RuntimeError("Metal readout needs the JAX CPU backend")
        self.n_params = p.n_params
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=3 * _MAX_GROUPS)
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
        return self._join(results, len(rows))

    @staticmethod
    def _join(results, width):
        if len(results) == width:
            return results
        chunks = (results[i : i + width] for i in range(0, len(results), width))
        return jax.tree.map(lambda *arrays: np.concatenate(arrays), *chunks)

    def _advance_chunk(self, groups, cts, following):
        # Each sweep can reuse its own buffers immediately after its adjoint.
        # Save its counters before the next forward resets them.
        def advance(sweep, lo, hi, ct, row):
            bar = sweep.run(hi - lo, cts=tuple(v[lo:hi] for v in ct))
            stats = sweep.stats.copy()
            forward = sweep.run(hi - lo, p=row[lo:hi], retain=True)
            return bar, stats, forward

        cts = jax.device_get(cts)
        jobs = [
            self.pool.submit(advance, sweep, lo, hi, ct, row)
            for sweeps, lo, hi in groups
            for sweep, ct, row in zip(sweeps, cts, following, strict=True)
        ]
        wait(jobs)
        bars, stats, fields = zip(*(j.result() for j in jobs), strict=True)
        self.gpu_seconds += sum(t for t, _ in stats)
        self.dispatches += int(sum(n for _, n in stats))
        return self._join(bars, len(cts)), self._join(fields, len(cts))

    def _groups(self, n):
        # Overlap CPU assembly and adjoints with other groups' GPU solves.
        # Each group owns its factors through reverse. Avoid tiny dispatches.
        count = min(_MAX_GROUPS, max(1, (n + 2) // 5))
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
        # Process a short tail first. When cancellation forces replay,
        # we can reuse a full chunk's factors instead of the tail's factors.
        if grad and len(starts) > 1 and 0 < len(x) % _BATCH < _SHORT_TAIL:
            starts.insert(0, starts.pop())
        fields = [None] * len(starts)
        parts = [None] * len(starts)
        aligned = False
        pending = None
        for start in starts:
            stop = min(start + _BATCH, len(x))
            groups = self._groups(stop - start)
            if pending is None:
                params = tuple(r[start:stop] for r in rows)
                retain = grad and (not aligned or start == starts[-1])
                forward = self._modulations(groups, params, False, retain=retain)
            else:
                forward, pending = pending, None
            fields[start // _BATCH] = forward
            aligned = aligned or cancellation(forward, self.groups[0], self.floor, self.frequencies)
            if not aligned:
                if grad:
                    value_aux, cts = self.differentiate(forward)
                    # Only chain consecutive full chunks. A short tail can run first.
                    if stop - start == _BATCH and stop + _BATCH <= len(x):
                        following = tuple(r[stop : stop + _BATCH] for r in rows)
                        bars, pending = self._advance_chunk(groups, cts, following)
                    else:
                        bars = self._modulations(groups, cts, True)
                    part = value_aux, self.pull(x[start:stop], bars)
                else:
                    part = self.score(forward)
                parts[start // _BATCH] = jax.device_get(part)
            if pending is None and not (aligned and grad and start == starts[-1]):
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
