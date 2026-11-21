"""Gather-only static takes and segment sums (``_static_index``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from differometor_fast import _static_index as SI

CASES = [
    ((7, 9), 1, (4,)),
    ((7, 9), 0, (12,)),  # duplicates
    ((5, 6, 2), 1, (2, 3)),
    ((5, 6, 2), 2, (5,)),
    ((8,), 0, ()),
    ((5, 6), 1, (0,)),
]


def _case(shape, axis, ishape, seed=0):
    rng = np.random.default_rng(seed + len(shape) + axis)
    x = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    idx = rng.integers(-shape[axis], shape[axis], size=ishape)
    return rng, x, idx


def _reference_take(x, idx, axis):
    return jnp.take(x, np.where(idx < 0, idx + x.shape[axis], idx), axis=axis)


def _reference_segment_sum(v, idx, axis, n):
    zeros = jnp.zeros(v.shape[:axis] + (n,) + v.shape[axis + idx.ndim :], v.dtype)
    flat = v.reshape(v.shape[:axis] + (idx.size,) + v.shape[axis + idx.ndim :])
    return zeros.at[(slice(None),) * axis + (idx.ravel(),)].add(flat)


def _primitives(fun, *args):
    found = set()

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            found.add(eqn.primitive.name)
            for value in eqn.params.values():
                inner = getattr(value, "jaxpr", value)
                if hasattr(inner, "eqns"):
                    walk(inner)

    walk(jax.make_jaxpr(fun)(*args).jaxpr)
    return found


@pytest.mark.parametrize("shape, axis, ishape", CASES)
def test_take_and_segment_sum_values(shape, axis, ishape):
    rng, x, idx = _case(shape, axis, ishape)
    assert np.array_equal(SI.take(x, idx, axis), _reference_take(x, idx, axis))
    assert np.array_equal(jax.jit(lambda x: SI.take(x, idx, axis))(x), _reference_take(x, idx, axis))
    wrapped = np.where(idx < 0, idx + shape[axis], idx)
    v = jnp.asarray(rng.normal(size=shape[:axis] + idx.shape + shape[axis + 1 :]))
    got = jax.jit(lambda v: SI.segment_sum(v, wrapped, axis, shape[axis]))(v)
    assert np.array_equal(got, _reference_segment_sum(v, wrapped, axis, shape[axis]))  # same additions, same order


@pytest.mark.parametrize("shape, axis, ishape", CASES)
def test_derivatives_and_batching_match_jnp(shape, axis, ishape):
    rng, x, idx = _case(shape, axis, ishape)

    def loss(take):
        return lambda x: jnp.sum(
            jnp.sin(take(x * x, idx, axis))
            * jnp.arange(1.0, 1.0 + np.prod(idx.shape)).reshape(
                (1,) * axis + idx.shape + (1,) * (len(shape) - axis - 1)
            )
        )

    ours, ref = loss(SI.take), loss(_reference_take)
    real = x.real
    np.testing.assert_allclose(jax.grad(ours)(real), jax.grad(ref)(real), rtol=1e-13, atol=1e-13)
    tangent = jnp.ones_like(real)
    np.testing.assert_allclose(jax.jvp(ours, (real,), (tangent,))[1], jax.jvp(ref, (real,), (tangent,))[1], rtol=1e-13)
    # Hessian-vector product: forward over reverse through both primitives.
    hvp = lambda f: jax.jvp(jax.grad(f), (real,), (tangent,))[1]  # noqa: E731
    np.testing.assert_allclose(hvp(ours), hvp(ref), rtol=1e-12, atol=1e-12)
    # vmap over a new leading and a new trailing axis.
    stacked = jnp.stack([x, 2 * x])
    for in_axes in (0, len(shape)):
        batch = jnp.moveaxis(stacked, 0, in_axes)
        got = jax.vmap(lambda x: SI.take(x, idx, axis), in_axes=in_axes)(batch)
        want = jax.vmap(lambda x: _reference_take(x, idx, axis), in_axes=in_axes)(batch)
        assert np.array_equal(got, want)
        np.testing.assert_allclose(
            jax.vmap(jax.grad(ours), in_axes=in_axes)(batch.real),
            jax.vmap(jax.grad(ref), in_axes=in_axes)(batch.real),
            rtol=1e-13,
            atol=1e-13,
        )
    transpose = jax.linear_transpose(lambda x: SI.take(x, idx, axis), x)
    ct = SI.take(x, idx, axis)
    np.testing.assert_allclose(
        transpose(ct)[0], jax.linear_transpose(lambda x: _reference_take(x, idx, axis), x)(ct)[0]
    )


def test_reverse_mode_is_gather_only():
    rng = np.random.default_rng(3)
    idx = rng.integers(0, 50, size=200)  # about four entries per target
    x = jnp.asarray(rng.normal(size=(3, 50)))

    def f(x):
        y = SI.take(x, idx, 1)
        return jnp.sum(SI.segment_sum(y * y, idx, 1, 50) ** 2)

    assert not {"scatter", "scatter-add", "scatter_add"} & _primitives(jax.grad(f), x)
    ref = lambda x: jnp.sum(_reference_segment_sum(_reference_take(x, idx, 1) ** 2, idx, 1, 50) ** 2)  # noqa: E731
    np.testing.assert_allclose(jax.grad(f)(x), jax.grad(ref)(x), rtol=1e-13)


def test_skewed_segment_sum_uses_a_scatter():
    idx = np.zeros(400, np.int64)  # target 0 receives 392 entries
    idx[::50] = np.arange(8)
    v = jnp.arange(400.0)
    f = lambda v: SI.segment_sum(v, idx, 0, 100)  # noqa: E731
    assert "stablehlo.scatter" in jax.jit(f).lower(v).as_text()
    np.testing.assert_array_equal(f(v), _reference_segment_sum(v, idx, 0, 100))
