"""Static-index gathers and scatters on complex arrays through float64 views.

XLA:GPU cannot scatter elements wider than 64 bits natively; it rewrites such scatters
(complex128 set, add or mul, including those created by autodiff of a complex gather)
into a serial loop over the scatter indices.  Every helper here moves complex data as a
trailing (re, im) float64 pair, so scatters stay parallel and the autodiff transposes of
the gathers are float64 scatter-adds.  Real arrays pass through unchanged.

Other backends (CPU) gather and scatter complex data natively: the views only cost copies
there (~30 % of a CPU value_and_grad was (re, im) packing, docs/profile-2026-10-24.md).
Gathers and copies move the same bits either way, and a complex scatter-add adds the real
and imaginary parts in the same order; XLA fuses the two forms differently, so results agree
to round-off.
"""

from __future__ import annotations

import numpy as np

from . import _lazy, _profile
from ._lazy import jax, jnp, lax

SI = _lazy.Module(__package__ + "._static_index")  # registers JAX primitives when imported


def static(x, name="array"):
    """Concrete numpy copy of a build-time array (index arrays must not be traced)."""
    try:
        return np.asarray(x)
    except Exception as exc:  # TracerArrayConversionError
        raise TypeError(
            f"differometor_fast needs a concrete `{name}`: close over the arrays built by "
            "run_build_step instead of passing them through jit/vmap"
        ) from exc


def complex_views():
    """Complex data moves through float64 views on GPU only."""
    return jax.default_backend() == "gpu"


def ri(x):
    return jnp.stack([jnp.real(x), jnp.imag(x)], axis=-1)


def cx(y):
    return lax.complex(y[..., 0], y[..., 1])


def _ix(axis, idx):
    return (slice(None),) * axis + (idx,)


def _static_gather(x, idx, axis):
    """``x.at[_ix(axis, idx)].get(mode="promise_in_bounds")`` for a NumPy integer ``idx``:
    the same gather, with the index normalization done here instead of in the program."""
    n = x.shape[axis]
    idx = np.where(idx < 0, idx + n, idx).astype(np.int32 if n <= np.iinfo(np.int32).max else np.int64)
    rest = x.ndim - axis - 1
    dims = lax.GatherDimensionNumbers(
        offset_dims=tuple(range(axis)) + tuple(range(axis + idx.ndim, axis + idx.ndim + rest)),
        collapsed_slice_dims=(axis,),
        start_index_map=(axis,),
    )
    sizes = x.shape[:axis] + (1,) + x.shape[axis + 1 :]
    return lax.gather(x, idx[..., None], dims, sizes, mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS)


def take(x, idx, axis=0):
    """x[..., idx, ...] along ``axis`` (idx: static numpy or traced int array)."""
    axis = axis % x.ndim
    if jnp.iscomplexobj(x) and complex_views():
        return cx(take(ri(x), idx, axis))
    if isinstance(idx, np.ndarray) and idx.dtype.kind in "iu" and _profile.static_gathers():
        if _profile.gather_transposes():
            return SI.take(x, idx, axis)
        return _static_gather(x, idx, axis)
    return x.at[_ix(axis, idx)].get(mode="promise_in_bounds")


def add_at(x, idx, vals, axis=0):
    """x.at[..., idx, ...].add(vals)."""
    axis = axis % x.ndim
    if isinstance(idx, np.ndarray) and idx.dtype.kind in "iu" and _profile.gather_transposes() and not complex_views():
        dt = jnp.result_type(x, vals)
        n = x.shape[axis]
        idx = np.where(idx < 0, idx + n, idx)
        vals = jnp.broadcast_to(vals, x.shape[:axis] + idx.shape + x.shape[axis + 1 :]).astype(dt)
        return x.astype(dt) + SI.segment_sum(vals, idx, axis, n)
    if jnp.iscomplexobj(x) or jnp.iscomplexobj(vals):
        x, vals = jnp.asarray(x, jnp.complex128), jnp.asarray(vals, jnp.complex128)
        if not complex_views():
            return x.at[_ix(axis, idx)].add(vals)
        return cx(ri(x).at[_ix(axis, idx)].add(ri(vals)))
    return x.at[_ix(axis, idx)].add(vals)


def set_at(x, idx, vals, axis=0):
    """x.at[..., idx, ...].set(vals) for static, unique idx: a concatenate plus one
    gather (no scatter at all), so its transpose is a gather too."""
    axis = axis % x.ndim
    idx = np.asarray(idx).ravel()
    n = x.shape[axis]
    vals = jnp.broadcast_to(vals, x.shape[:axis] + (idx.size,) + x.shape[axis + 1 :]).astype(jnp.result_type(x, vals))
    assert np.unique(idx).size == idx.size, "set_at needs unique indices"
    src = np.arange(n)
    src[idx] = n + np.arange(idx.size)
    return take(jnp.concatenate([x.astype(vals.dtype), vals], axis=axis), src, axis)


def spmv(rows, cols, vals, x, n_out):
    """y = S x for sparse S given by (rows, cols, vals); x is (n,) or (n, k)."""
    vals = jnp.reshape(vals, vals.shape + (1,) * (x.ndim - 1))
    return add_at(jnp.zeros((n_out, *x.shape[1:]), jnp.result_type(vals, x)), rows, vals * take(x, cols), 0)


def cross_pairs(a, a_key, b, b_key, size):
    """For each key 0..size-1 in turn, every (x, y) with x in ``a`` and y in ``b`` under that
    key (x-major, both in their given order): the loop
    ``for k: p1 += repeat(a[a_key == k], nb); p2 += tile(b[b_key == k], na)`` without one."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    ao, bo = np.argsort(a_key, kind="stable"), np.argsort(b_key, kind="stable")
    ca, cb = np.bincount(a_key, minlength=size), np.bincount(b_key, minlength=size)
    count = ca * cb
    key = np.repeat(np.arange(size), count)
    t = np.arange(key.size) - np.repeat(np.cumsum(count) - count, count)
    width = cb[key]
    p1 = a[ao][(np.cumsum(ca) - ca)[key] + t // np.maximum(width, 1)]
    p2 = b[bo][(np.cumsum(cb) - cb)[key] + t % np.maximum(width, 1)]
    return p1, p2
