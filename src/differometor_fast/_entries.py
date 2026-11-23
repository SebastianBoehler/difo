"""Grouped evaluation of differometor's component functions.

differometor evaluates ``vmap(lambda i, x: lax.switch(i, FUNCTIONS, x))`` with a batched
function index, which lowers to every branch for every matrix entry and every sweep row,
followed by a select.  Here the function indices are concrete build-time constants: each
``FUNCTIONS[g]`` runs only on its own entries, and entries that do not read a swept
parameter (e.g. the frequency) are evaluated once instead of once per sweep row.
"""

from __future__ import annotations

import contextlib
import functools
import sys
import types
from dataclasses import dataclass

import numpy as np
from differometor.components import FUNCTIONS

from . import _indexing as C
from ._components import COLD_FUNCTIONS
from ._lazy import jnp, vmap
from ._profile import cold_level_mode, host_entries_enabled, use_cold_components


@dataclass(frozen=True)
class EntryPlan:
    groups: tuple  # ((function_index, entry_ids, depends_on_sweep), ...)
    gather: np.ndarray  # (M,) flat position of output m among the concatenated group outputs
    fii: np.ndarray  # function input indices (K, n_inputs)
    rows: np.ndarray  # (M,) matrix row of output m
    cols: np.ndarray  # (M,) matrix column of output m


@functools.lru_cache(maxsize=None)
def _scalar_jaxpr(function, n):
    """``function`` traced on a tuple of ``n`` scalars, or None if it cannot be."""
    from ._lazy import jax

    try:
        return jax.make_jaxpr(lambda *s: function(tuple(s)))(*([np.float64(0.5)] * n))
    except Exception:  # noqa: BLE001  (a function that needs a real array)
        return None


@functools.lru_cache(maxsize=None)
def used_inputs(g, n):
    """Which of the ``n`` input slots ``FUNCTIONS[g]`` reads (structurally: the inputs the
    traced function's outputs depend on), as a bool tuple.  Unused slots are padding, which
    differometor fills with parameter 0; a function that cannot be traced on a tuple of
    scalars counts as reading every slot."""
    closed = _scalar_jaxpr(FUNCTIONS[g], n)
    try:  # private JAX API; without it every slot counts as read (exact, only slower)
        from jax._src.interpreters import partial_eval as pe
    except Exception:  # noqa: BLE001
        return (True,) * n
    if closed is None:
        return (True,) * n
    _, used = pe.dce_jaxpr(closed.jaxpr, [True] * len(closed.jaxpr.outvars))
    return tuple(bool(u) for u in used)


_HOST_ANALYSIS = [False]


@contextlib.contextmanager
def host_analysis():
    """Plans made in this block read the used inputs from a NumPy evaluation (no JAX)."""
    old, _HOST_ANALYSIS[0] = _HOST_ANALYSIS[0], True
    try:
        yield
    finally:
        _HOST_ANALYSIS[0] = old


def _used_inputs_function():
    if _HOST_ANALYSIS[0] or (host_entries_enabled() and cold_level_mode("cpu") == "host" and use_cold_components()):
        from ._host_entries import host_used_inputs

        return host_used_inputs
    return used_inputs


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
        used = _used_inputs_function()
        reads &= np.array([used(int(g), fii.shape[1]) for g in fidx], bool).reshape(reads.shape)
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


_DIRECT = {"enabled": None}


def set_direct_entries(enabled: bool | None) -> bool | None:
    """Call each component function once on whole (rows, entries) input columns instead of
    under ``vmap(vmap(...))``; returns the previous setting.

    ``None`` (the default) enables it under the cold CPU profile only. Per element the
    inputs and the operations are the same; tracing skips the two batching levels. A
    function runs on columns only if its scalar program uses elementwise operations and the
    array literals and indexing of ``standardize_output`` style code (``_columns_ok``).
    It runs with a private copy of its module's functions in which ``standardize_output``
    stacks arrays. A function that fails on columns falls back to ``vmap``."""
    old = _DIRECT["enabled"]
    _DIRECT["enabled"] = None if enabled is None else bool(enabled)
    return old


def direct_entries_enabled() -> bool:
    enabled = _DIRECT["enabled"]
    return use_cold_components() if enabled is None else enabled


_ELEMENTWISE = frozenset(
    "abs acos acosh add and asin asinh atan atan2 atanh cbrt ceil complex conj convert_element_type "
    "copy cos cosh div eq exp exp2 expm1 floor ge gt imag integer_pow is_finite le log log1p lt max "
    "min mul ne neg nextafter not or pow real rem round rsqrt select_n sign sin sinh sqrt square sub "
    "tan tanh xor".split()
)
# Building and indexing small arrays of scalars (``jnp.array([...])``, ``x[0]``) stacks
# columns along the same leading axis.
_STRUCTURAL = frozenset(("broadcast_in_dim", "concatenate", "slice", "squeeze"))
_CALLS = frozenset(("pjit", "jit", "closed_call", "custom_jvp_call", "custom_vjp_call"))


def _primitives(jaxpr, found):
    for eqn in jaxpr.eqns:
        found.add(eqn.primitive.name)
        for value in eqn.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    _primitives(inner, found)
    return found


@functools.lru_cache(maxsize=None)
def _columns_ok(function, n):
    """Whether ``function`` on a tuple of ``n`` scalars is elementwise: every primitive of
    its program is elementwise, a call, or array literal / indexing structure, and it
    returns a complex (4,) vector."""
    closed = _scalar_jaxpr(function, n)
    if closed is None:
        return False
    (out,) = closed.out_avals if len(closed.out_avals) == 1 else (None,)
    if out is None or out.shape != (4,) or out.dtype != np.complex128:
        return False
    return _primitives(closed.jaxpr, set()) <= _ELEMENTWISE | _STRUCTURAL | _CALLS


def _stack_output(output):
    """``standardize_output`` that also stacks equally shaped arrays (scalars: same values)."""
    output = list(output) + [0] * (4 - len(output))
    return jnp.stack(jnp.broadcast_arrays(*[jnp.asarray(o, dtype=jnp.complex128) for o in output]))


def _shadow(name, memo, overrides):
    """Copy a module's functions so they use private globals with the supplied overrides."""
    if name in memo:
        return memo[name]
    module = sys.modules[name]
    namespace = memo[name] = dict(vars(module))
    for key, value in vars(module).items():
        if isinstance(value, types.FunctionType) and value.__module__ == name:
            copy = types.FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            copy.__kwdefaults__ = value.__kwdefaults__
            namespace[key] = copy
        elif isinstance(value, types.ModuleType) and value.__name__ == _UPSTREAM and name != _UPSTREAM:
            namespace[key] = types.SimpleNamespace(**_shadow(_UPSTREAM, memo, overrides))
    namespace.update(overrides.get(name, {}))
    return namespace


_UPSTREAM = FUNCTIONS[0].__module__ if FUNCTIONS else "differometor.components"


@functools.lru_cache(maxsize=None)
def _column_function(function):
    """``function`` with array-stacking ``standardize_output``, or None."""
    return _copy_column_function(function, {_UPSTREAM: {"jnp": jnp, "standardize_output": _stack_output}})


def _copy_column_function(function, overrides):
    name = getattr(function, "__module__", None)
    module = sys.modules.get(name)
    if not isinstance(function, types.FunctionType) or getattr(module, function.__name__, None) is not function:
        return None
    memo = {}
    if name != _UPSTREAM:
        _shadow(_UPSTREAM, memo, overrides)
    return _shadow(name, memo, overrides)[function.__name__]


def _direct(function, g, src, fii):
    """FUNCTIONS[g] on columns: (R, K, n) inputs -> (R, K, 4), one gather per read slot."""
    n = fii.shape[1]
    used = used_inputs(g, n)
    shape = (src.shape[0], fii.shape[0])
    cols = tuple(C.take(src, fii[:, i], 1) if used[i] else jnp.zeros(shape, src.dtype) for i in range(n))
    y = _column_function(function)(cols)
    if y.ndim not in (1, 3) or y.shape[0] != 4 or (y.ndim == 3 and y.shape[1:] != shape):
        raise ValueError(f"unexpected column output shape {y.shape}")
    y = jnp.reshape(y, y.shape + (1,) * (3 - y.ndim))  # input-independent outputs: (4,)
    return jnp.moveaxis(jnp.broadcast_to(y, (y.shape[0], *shape)), 0, -1)


def _evaluate(function, g, src, fii, direct):
    if direct and _column_function(function) is not None and _columns_ok(function, fii.shape[1]):
        try:
            return _direct(function, g, src, fii)
        except Exception:  # noqa: BLE001  (not elementwise on arrays after all: vmap below)
            pass
    return vmap(vmap(function))(C.take(src, fii, 1))


def eval_entries(plan: EntryPlan, parameters):
    """Values (R, M) of the updated matrix entries; sweep-independent groups use row 0 only."""
    if host_entries_enabled() and cold_level_mode("cpu") == "host" and use_cold_components() and direct_entries_enabled():
        from ._host_entries import host_entries

        return host_entries(plan, parameters)
    functions = COLD_FUNCTIONS if use_cold_components() else FUNCTIONS
    direct = direct_entries_enabled()
    r = parameters.shape[0]
    parts = []
    for g, ks, is_dep in plan.groups:
        src = parameters if is_dep else parameters[:1]
        y = _evaluate(functions[g], g, src, plan.fii[ks], direct)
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
