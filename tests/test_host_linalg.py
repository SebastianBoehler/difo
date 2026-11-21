"""Host linear algebra with different matrix values under nested batching."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from differometor_fast import _sparselu as sl


@pytest.mark.parametrize("trans", [0, 1, 2])
def test_packed_host_solves_match_dense_on_distinct_batch_matrices(trans):
    rng = np.random.default_rng(51)
    n = 16
    pattern = rng.random((n, n)) < 0.2
    np.fill_diagonal(pattern, True)
    rows, cols = np.nonzero(pattern)
    plan = sl.make_lu_plan(n, rows, cols, root_min=3)
    a = pattern * (rng.normal(size=(2, 3, n, n)) + 1j * rng.normal(size=(2, 3, n, n)))
    a += 10 * np.eye(n)
    rhs = rng.normal(size=(2, 3, n, 2)) + 1j * rng.normal(size=(2, 3, n, 2))
    factor = jax.jit(jax.vmap(jax.vmap(lambda v: sl.factor(plan, v, "host"))))
    solve = jax.jit(jax.vmap(jax.vmap(lambda f, b: sl.solve(plan, f, b, trans, "host"))))

    factors = factor(jnp.asarray(a[..., rows, cols]))
    # Re-executing the factor program with other values preserves saved factors.
    other_factors = factor(jnp.asarray(2 * a[..., rows, cols]))
    lhs = a if trans == 0 else a.swapaxes(-2, -1)
    if trans == 2:
        lhs = lhs.conj()
    expected = np.linalg.solve(lhs, rhs)
    np.testing.assert_allclose(solve(factors, rhs), expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(solve(other_factors, rhs), expected / 2, rtol=1e-13, atol=1e-15)


def test_carrier_inverse_batches_with_different_unit_pivot_patterns():
    a = np.tile(np.eye(4, dtype=np.complex128), (2, 2, 1, 1))
    a[0, 0, 0, 1] = 0.3 + 0.1j
    a[0, 0, 1, 0] = -0.3j
    a[0, 1, 3, 1] = 0.7
    a[0, 1, 1, 2] = -0.2
    a[1, 0] *= 2
    a[1, 0, 0, 3] = -0.5j
    a[1, 1, 0, 0] = 2
    a[1, 1, 2, 0] = 0.6j
    invert = jax.jit(jax.vmap(jax.vmap(sl.host_inverse)))
    np.testing.assert_allclose(invert(a), np.linalg.inv(a), rtol=1e-13, atol=1e-15)
