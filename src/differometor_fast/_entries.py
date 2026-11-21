"""Grouped evaluation of differometor's component functions.

differometor evaluates ``vmap(lambda i, x: lax.switch(i, FUNCTIONS, x))`` with a batched
function index, which lowers to every branch for every matrix entry and every sweep row,
followed by a select.  Here the function indices are concrete build-time constants: each
``FUNCTIONS[g]`` runs only on its own entries, and entries that do not read a swept
parameter (e.g. the frequency) are evaluated once instead of once per sweep row.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from differometor.components import FUNCTIONS
from jax import vmap

from . import _indexing as C
from ._components import COLD_FUNCTIONS
from ._profile import use_cold_components


@dataclass(frozen=True)
class EntryPlan:
    groups: tuple  # ((function_index, entry_ids, depends_on_sweep), ...)
    gather: np.ndarray  # (M,) flat position of output m among the concatenated group outputs
    fii: np.ndarray  # function input indices (K, n_inputs)
    rows: np.ndarray  # (M,) matrix row of output m
    cols: np.ndarray  # (M,) matrix column of output m


@functools.lru_cache(maxsize=None)
def used_inputs(g, n):
    """Which of the ``n`` input slots ``FUNCTIONS[g]`` reads (structurally: the inputs the
    traced function's outputs depend on), as a bool tuple.  Unused slots are padding, which
    differometor fills with parameter 0; a function that cannot be traced on a tuple of
    scalars counts as reading every slot."""
    import jax

    try:  # private JAX API; without it every slot counts as read (exact, only slower)
        from jax._src.interpreters import partial_eval as pe

        closed = jax.make_jaxpr(lambda *s: FUNCTIONS[g](tuple(s)))(*([np.float64(0.5)] * n))
    except Exception:  # noqa: BLE001  (a function that needs a real array: assume all inputs)
        return (True,) * n
    _, used = pe.dce_jaxpr(closed.jaxpr, [True] * len(closed.jaxpr.outvars))
    return tuple(bool(u) for u in used)


def make_entry_plan(fii, fidx, out, mat, shape, changing, canonical=False):
    """Group the K component evaluations by function index and by sweep dependence.

    canonical: for entries that are only scatter-added into zeros (the noise sources), take
    each entry from the first of identical evaluations (same function, same inputs) and
    order the entries by position, provided no row receives more than two entries (then
    any order gives the same bits: (0 + a) + b == (0 + b) + a).  differometor's build
    orders such duplicates by Python's string hash (``PYTHONHASHSEED``), which otherwise
    changes the lowered program, and so the persistent-cache key, between processes.

    An entry depends on the sweep only if a slot its function actually reads (``used_inputs``)
    holds a swept parameter; the unused padding slots hold parameter 0 (the carrier sweep)
    and would otherwise make every entry sweep-dependent (evaluated once per sweep row)."""
    fii, fidx, out, mat = (C.static(v) for v in (fii, fidx, out, mat))
    fidx = np.clip(fidx, 0, len(FUNCTIONS) - 1)  # lax.switch clamps out-of-range indices
    reads = np.isin(fii, np.asarray(changing).ravel()) if fii.size else np.zeros((len(fidx), 0), bool)
    if fii.size:
        reads &= np.array([used_inputs(int(g), fii.shape[1]) for g in fidx], bool).reshape(reads.shape)
    dep = reads.any(axis=1) if fii.size else np.zeros(len(fidx), bool)
    groups, offset, slot = [], 0, np.full((len(fidx), 4), -1)
    for g in np.unique(fidx):
        for is_dep in (False, True):
            ks = np.nonzero((fidx == g) & (dep == is_dep))[0]
            if ks.size:
                groups.append((int(g), ks, is_dep))
                slot[ks] = offset + 4 * np.arange(ks.size)[:, None] + np.arange(4)
                offset += 4 * ks.size
    gather = slot[out[0], out[1]] if out.size else np.zeros(0, np.int64)
    assert (gather >= 0).all()
    rows, cols = mat[0] % shape[0], mat[1] % shape[1]
    if canonical and out.size and np.unique(rows, return_counts=True)[1].max() <= 2:
        sig = np.concatenate([fidx[:, None], fii.reshape(len(fidx), -1)], axis=1)
        _, first, inv = np.unique(sig, axis=0, return_index=True, return_inverse=True)
        gather = slot[first[np.ravel(inv)][out[0]], out[1]]
        order = np.lexsort((cols, rows))
        gather, rows, cols = gather[order], rows[order], cols[order]
    return EntryPlan(tuple(groups), gather, fii, rows, cols)


_DIRECT = {"enabled": False}


def set_direct_entries(enabled: bool) -> bool:
    """Call each component function once on whole (rows, entries) input columns instead of
    under ``vmap(vmap(...))``; returns the previous setting.

    Only valid when every function in ``FUNCTIONS`` is elementwise in its inputs and its
    ``standardize_output`` stacks array outputs (``jnp.stack`` of broadcast entries, not
    ``jnp.array`` of a list with scalar padding, which needs scalars).  The values are the
    same element by element; tracing skips the two batching levels per operation."""
    old = _DIRECT["enabled"]
    _DIRECT["enabled"] = bool(enabled)
    return old


def _direct(function, g, src, fii):
    """FUNCTIONS[g] on columns: (R, K, n) inputs -> (R, K, 4), one gather per read slot."""
    n = fii.shape[1]
    used = used_inputs(g, n)
    shape = (src.shape[0], fii.shape[0])
    cols = tuple(C.take(src, fii[:, i], 1) if used[i] else jnp.zeros(shape, src.dtype) for i in range(n))
    y = function(cols)
    y = jnp.reshape(y, y.shape + (1,) * (3 - y.ndim))  # input-independent outputs: (4,)
    return jnp.moveaxis(jnp.broadcast_to(y, (y.shape[0], *shape)), 0, -1)


def eval_entries(plan: EntryPlan, parameters):
    """Values (R, M) of the updated matrix entries; sweep-independent groups use row 0 only."""
    functions = COLD_FUNCTIONS if use_cold_components() else FUNCTIONS
    r = parameters.shape[0]
    parts = []
    for g, ks, is_dep in plan.groups:
        src = parameters if is_dep else parameters[:1]
        if _DIRECT["enabled"]:
            y = _direct(functions[g], g, src, plan.fii[ks])
        else:
            y = vmap(vmap(functions[g]))(C.take(src, plan.fii[ks], 1))
        parts.append(jnp.broadcast_to(y, (r, *y.shape[1:])).reshape(r, -1))
    if not parts:
        return jnp.zeros((r, 0), jnp.complex128)
    return C.take(jnp.concatenate(parts, axis=1), plan.gather, 1)


def eval_entries_many(jobs):
    """``[eval_entries(plan, parameters) for plan, parameters in jobs]`` with one call of
    each component function per (function, sweep dependence, rows, dtype) across all jobs.
    Each element sees exactly the inputs it sees in ``eval_entries``; only the batching of
    the elementwise evaluation changes."""
    functions = COLD_FUNCTIONS if use_cold_components() else FUNCTIONS
    buckets, outs = {}, {}
    for i, (plan, parameters) in enumerate(jobs):
        for j, (g, ks, is_dep) in enumerate(plan.groups):
            src = parameters if is_dep else parameters[:1]
            x = C.take(src, plan.fii[ks], 1)
            buckets.setdefault((g, is_dep, x.shape[0], x.dtype), []).append(((i, j), x))
    for (g, *_), items in buckets.items():
        xs = [x for _, x in items]
        y = vmap(vmap(functions[g]))(xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=1))
        cuts = np.cumsum([x.shape[1] for x in xs])[:-1]
        for (key, _), part in zip(items, jnp.split(y, cuts, axis=1) if len(xs) > 1 else [y]):
            outs[key] = part
    vals = []
    for i, (plan, parameters) in enumerate(jobs):
        r = parameters.shape[0]
        parts = [
            jnp.broadcast_to(outs[i, j], (r, *outs[i, j].shape[1:])).reshape(r, -1) for j in range(len(plan.groups))
        ]
        vals.append(
            C.take(jnp.concatenate(parts, axis=1), plan.gather, 1) if parts else jnp.zeros((r, 0), jnp.complex128)
        )
    return vals
