"""Gather-only static-index takes and segment sums, each the other's transpose.

``jnp`` indexing with a static integer array lowers to a gather whose transpose is a
scatter-add, and the reverse of a scatter-add is a gather.  Without XLA's CPU fusion
emitters (``--xla_cpu_use_fusion_emitters=false``, cold profile) every scatter becomes a
serial ``while`` loop: one condition and one body computation for LLVM to compile, and a
loop over the indices at run time.  The two linear primitives here keep both directions
gather-only:

* ``take(x, idx, axis)``: ``x[..., idx, ...]`` (one gather);
* ``segment_sum(v, idx, axis, n)``: ``zeros(n).at[idx].add(v)`` along ``axis`` as K gathers
  of a padded (n, K) table of the source positions per target (in source order), added
  one after another: the same additions in the same order as the scatter-add. Index sets
  where some target receives more than ``MAX_TERMS`` entries use the scatter-add.

Both support ``jvp``, ``vmap`` and transposition.
"""

from __future__ import annotations

import numpy as np
from jax import lax
from jax import numpy as jnp
from jax.interpreters import ad, batching, mlir

try:  # already loaded by jax; the public jax.extend package costs about 6 ms to import
    from jax._src.core import Primitive
except ImportError:  # pragma: no cover
    from jax.extend.core import Primitive


class Index:
    """A static integer index array as a hashable primitive parameter (identity equality)."""

    __slots__ = ("array", "_table")

    def __init__(self, array):
        self.array = np.asarray(array)
        self._table = {}

    def table(self, n):
        """(n, K) source positions per target, padded with ``array.size`` (the zero row)."""
        hit = self._table.get(n)
        if hit is None:
            hit = self._table[n] = _ell(self.array.ravel(), n)
        return hit


def _ell(idx, n):
    m = idx.size
    counts = np.bincount(idx, minlength=n)
    k = max(int(counts.max()) if m else 1, 1)
    order = np.argsort(idx, kind="stable")
    rank = np.arange(m) - np.repeat(np.cumsum(counts) - counts, counts)
    table = np.full((n, k), m, np.int64)
    table[idx[order], rank] = order
    return table


def _gather(x, idx, axis):
    """``x[..., idx, ...]`` for a non-negative NumPy integer ``idx`` (any shape)."""
    idx = idx.astype(np.int32 if x.shape[axis] <= np.iinfo(np.int32).max else np.int64)
    rest = x.ndim - axis - 1
    dims = lax.GatherDimensionNumbers(
        offset_dims=tuple(range(axis)) + tuple(range(axis + idx.ndim, axis + idx.ndim + rest)),
        collapsed_slice_dims=(axis,),
        start_index_map=(axis,),
    )
    sizes = x.shape[:axis] + (1,) + x.shape[axis + 1 :]
    return lax.gather(x, idx[..., None], dims, sizes, mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS)


def _segment_sum(v, idx: Index, axis, n):
    a = idx.array
    flat = lax.reshape(v, v.shape[:axis] + (a.size,) + v.shape[axis + a.ndim :])
    table = idx.table(n)
    if table.shape[1] > MAX_TERMS:  # some target receives many entries: one scatter-add
        zeros = jnp.zeros(flat.shape[:axis] + (n,) + flat.shape[axis + 1 :], v.dtype)
        return zeros.at[(slice(None),) * axis + (a.ravel(),)].add(flat)
    # lax only: the lowering traces this function once per call site.
    # JAX 0.9 CPU can leave the extra slice unwritten in the eager pad kernel.
    zero_shape = flat.shape[:axis] + (1,) + flat.shape[axis + 1 :]
    padded = lax.concatenate((flat, jnp.zeros(zero_shape, v.dtype)), axis)
    # One gather per term, added in source order: the scatter-add's sums, bit for bit
    # (0 + x == x). A single (n, K) gather and a reduction ran 4x slower at -O0, through
    # its K times larger intermediate.
    total = _gather(padded, table[:, 0], axis)
    for k in range(1, table.shape[1]):
        total = lax.add(total, _gather(padded, table[:, k], axis))
    return total


MAX_TERMS = 16  # targets with more entries than this use a scatter-add
take_p = Primitive("static_take")
segment_sum_p = Primitive("static_segment_sum")


def take(x, idx, axis=0):
    """``x[..., idx, ...]`` along ``axis`` for a static NumPy integer ``idx`` (negative entries wrap)."""
    axis = axis % x.ndim
    n = x.shape[axis]
    idx = np.asarray(idx)
    idx = np.where(idx < 0, idx + n, idx)
    return take_p.bind(x, idx=Index(idx), axis=axis)


def segment_sum(v, idx, axis, n):
    """``zeros(n).at[idx].add(v)`` along ``axis`` (``v`` has ``idx.shape`` there)."""
    return segment_sum_p.bind(v, idx=idx if isinstance(idx, Index) else Index(idx), axis=axis, n=n)


def _take_shape(x, idx, axis):
    return x.shape[:axis] + idx.array.shape + x.shape[axis + 1 :]


def _segment_shape(v, idx, axis, n):
    return v.shape[:axis] + (n,) + v.shape[axis + idx.array.ndim :]


take_p.def_abstract_eval(lambda x, *, idx, axis: x.update(shape=_take_shape(x, idx, axis)))
segment_sum_p.def_abstract_eval(lambda v, *, idx, axis, n: v.update(shape=_segment_shape(v, idx, axis, n)))
take_p.def_impl(lambda x, *, idx, axis: _gather(x, idx.array, axis))
segment_sum_p.def_impl(_segment_sum)
_take_lowering = mlir.lower_fun(lambda x, *, idx, axis: _gather(x, idx.array, axis), multiple_results=False)
_segment_lowering = mlir.lower_fun(_segment_sum, multiple_results=False)

try:  # emit the few StableHLO ops directly: lower_fun traces a jaxpr per call site
    from jax._src.lib.mlir.dialects import hlo as _hlo
except ImportError:  # pragma: no cover
    try:
        from jax.extend.mlir.dialects import stablehlo as _hlo
    except ImportError:
        _hlo = None


def _gather_ir(x, shape, idx, axis):
    rest = len(shape) - axis - 1
    dims = _hlo.GatherDimensionNumbers.get(
        offset_dims=list(range(axis)) + list(range(axis + idx.ndim, axis + idx.ndim + rest)),
        collapsed_slice_dims=[axis],
        operand_batching_dims=[],
        start_indices_batching_dims=[],
        start_index_map=[axis],
        index_vector_dim=idx.ndim,
    )
    sizes = [*shape[:axis], 1, *shape[axis + 1 :]]
    indices = mlir.ir_constant(np.asarray(idx, np.int32)[..., None])
    return _hlo.gather(x, indices, dims, mlir.dense_int_array(sizes))


def _take_ir(ctx, x, *, idx, axis):
    if _hlo is None or ctx.avals_in[0].shape[axis] > np.iinfo(np.int32).max:
        return _take_lowering(ctx, x, idx=idx, axis=axis)
    return [_gather_ir(x, ctx.avals_in[0].shape, idx.array, axis)]


def _segment_ir(ctx, v, *, idx, axis, n):
    table = idx.table(n)
    aval = ctx.avals_in[0]
    if _hlo is None or table.shape[1] > MAX_TERMS or idx.array.ndim != 1 or idx.array.size >= np.iinfo(np.int32).max:
        return _segment_lowering(ctx, v, idx=idx, axis=axis, n=n)
    low, high = [0] * aval.ndim, [0] * aval.ndim
    high[axis] = 1
    zero = mlir.ir_constant(np.zeros((), aval.dtype))
    padded = _hlo.pad(
        v, zero, mlir.dense_int_array(low), mlir.dense_int_array(high), mlir.dense_int_array([0] * aval.ndim)
    )
    shape = list(aval.shape)
    shape[axis] += 1
    total = _gather_ir(padded, shape, table[:, 0], axis)
    for k in range(1, table.shape[1]):
        total = _hlo.add(total, _gather_ir(padded, shape, table[:, k], axis))
    return [total]


mlir.register_lowering(take_p, _take_ir)
mlir.register_lowering(segment_sum_p, _segment_ir)


def _take_transpose(ct, x, *, idx, axis):
    n = x.aval.shape[axis]
    if type(ct) is ad.Zero:
        return [ad.Zero(x.aval)]
    return [segment_sum_p.bind(ct, idx=idx, axis=axis, n=n)]


def _segment_transpose(ct, v, *, idx, axis, n):
    if type(ct) is ad.Zero:
        return [ad.Zero(v.aval)]
    return [take_p.bind(ct, idx=idx, axis=axis)]


ad.deflinear2(take_p, _take_transpose)
ad.deflinear2(segment_sum_p, _segment_transpose)


def _front(x, d):
    """Move axis ``d`` to the front (``lax.transpose``: no nested ``jit`` trace)."""
    if d == 0:
        return x
    return lax.transpose(x, (d, *(i for i in range(x.ndim) if i != d)))


def _take_batch(args, dims, *, idx, axis):
    (x,), (d,) = args, dims
    if d is batching.not_mapped:
        return take_p.bind(x, idx=idx, axis=axis), d
    return take_p.bind(_front(x, d), idx=idx, axis=axis + 1), 0


def _segment_batch(args, dims, *, idx, axis, n):
    (v,), (d,) = args, dims
    if d is batching.not_mapped:
        return segment_sum_p.bind(v, idx=idx, axis=axis, n=n), d
    return segment_sum_p.bind(_front(v, d), idx=idx, axis=axis + 1, n=n), 0


batching.primitive_batchers[take_p] = _take_batch
batching.primitive_batchers[segment_sum_p] = _segment_batch
