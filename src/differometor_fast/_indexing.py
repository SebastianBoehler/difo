"""Static-index gathers and scatters on complex arrays through float64 views.

XLA:GPU cannot scatter elements wider than 64 bits natively; it rewrites such scatters
(complex128 set, add or mul, including those created by autodiff of a complex gather)
into a serial loop over the scatter indices.  Every helper here moves complex data as a
trailing (re, im) float64 pair, so scatters stay parallel and the autodiff transposes of
the gathers are float64 scatter-adds.  Real arrays pass through unchanged.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax


def static(x, name="array"):
    """Concrete numpy copy of a build-time array (index arrays must not be traced)."""
    try:
        return np.asarray(x)
    except Exception as exc:  # TracerArrayConversionError
        raise TypeError(
            f"differometor_fast needs a concrete `{name}`: close over the arrays built by "
            "run_build_step instead of passing them through jit/vmap") from exc


def ri(x):
    return jnp.stack([jnp.real(x), jnp.imag(x)], axis=-1)


def cx(y):
    return lax.complex(y[..., 0], y[..., 1])


def _ix(axis, idx):
    return (slice(None),) * axis + (idx,)


def take(x, idx, axis=0):
    """x[..., idx, ...] along ``axis`` (idx: static numpy or traced int array)."""
    axis = axis % x.ndim
    if jnp.iscomplexobj(x):
        return cx(ri(x).at[_ix(axis, idx)].get(mode="promise_in_bounds"))
    return x.at[_ix(axis, idx)].get(mode="promise_in_bounds")


def add_at(x, idx, vals, axis=0):
    """x.at[..., idx, ...].add(vals)."""
    axis = axis % x.ndim
    if jnp.iscomplexobj(x) or jnp.iscomplexobj(vals):
        x, vals = jnp.asarray(x, jnp.complex128), jnp.asarray(vals, jnp.complex128)
        return cx(ri(x).at[_ix(axis, idx)].add(ri(vals)))
    return x.at[_ix(axis, idx)].add(vals)


def set_at(x, idx, vals, axis=0):
    """x.at[..., idx, ...].set(vals) for static, unique idx: a concatenate plus one
    gather (no scatter at all), so its transpose is a gather too."""
    axis = axis % x.ndim
    idx = np.asarray(idx).ravel()
    n = x.shape[axis]
    vals = jnp.broadcast_to(vals, x.shape[:axis] + (idx.size,) + x.shape[axis + 1:]).astype(
        jnp.result_type(x, vals))
    assert np.unique(idx).size == idx.size, "set_at needs unique indices"
    src = np.arange(n)
    src[idx] = n + np.arange(idx.size)
    return take(jnp.concatenate([x.astype(vals.dtype), vals], axis=axis), src, axis)


def spmv(rows, cols, vals, x, n_out):
    """y = S x for sparse S given by (rows, cols, vals); x is (n,) or (n, k)."""
    vals = jnp.reshape(vals, vals.shape + (1,) * (x.ndim - 1))
    return add_at(jnp.zeros((n_out, *x.shape[1:]), jnp.result_type(vals, x)), rows, vals * take(x, cols), 0)
