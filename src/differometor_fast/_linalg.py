"""Dense LU solve from public JAX primitives.

``lu_solve(lu, perm, b, trans)`` takes the packed factors and the *permutation* returned
by ``jax.lax.linalg.lu`` (not LAPACK pivots, which is what ``jax.scipy.linalg.lu_solve``
expects).  It performs the same two triangular solves and row permutation as JAX's own
internal LU solve, so results are bitwise identical to it.  Unbatched: call under vmap.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax
from jax.lax.linalg import triangular_solve


def lu_solve(lu, perm, b, trans=0):
    """Solve A x = b (trans 0), A^T x = b (1) or A^H x = b (2) for A = P^T L U.

    lu: (n, n) packed L\\U; perm: (n,) permutation from ``lax.linalg.lu``; b: (n,) or (n, k).
    """
    if trans not in (0, 1, 2):
        raise ValueError(f"trans must be 0, 1 or 2, got {trans}")
    n = lu.shape[0]
    x = jnp.reshape(b, (n, -1))
    if trans == 0:
        x = x[perm, :]
        x = triangular_solve(lu, x, left_side=True, lower=True, unit_diagonal=True)
        x = triangular_solve(lu, x, left_side=True, lower=False)
    else:
        conj = trans == 2
        x = triangular_solve(lu, x, left_side=True, lower=False, transpose_a=True, conjugate_a=conj)
        x = triangular_solve(lu, x, left_side=True, lower=True, unit_diagonal=True, transpose_a=True, conjugate_a=conj)
        _, inv = lax.sort_key_val(perm, lax.iota(perm.dtype, n))
        x = x[inv, :]
    return jnp.reshape(x, b.shape)


def loop_refined(solve, steps):
    """Build a refined solver with one compiled solve body for all iterations."""
    if steps <= 0:
        return lambda _, rhs: solve(rhs)

    def refined(matvec, rhs):
        def body(i, x):
            first = i == 0
            residual = lax.cond(first, lambda: rhs, lambda: rhs - matvec(x))
            correction = solve(residual)
            return jnp.where(first, correction, x + correction)

        return lax.fori_loop(0, steps + 1, body, jnp.zeros_like(rhs))

    return refined
