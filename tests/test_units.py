"""Fast unit tests: LU-solve wrapper, sparse LU, indexing helpers, scope checks, health screen."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import problem
from jax import lax

import differometor_fast as dff
from differometor_fast import _indexing as C
from differometor_fast import _sparselu as SL
from differometor_fast._linalg import lu_solve


def _rand_c(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


@pytest.mark.parametrize("trans", [0, 1, 2])
@pytest.mark.parametrize("k", [None, 3])
def test_lu_solve_bitwise_matches_jax(trans, k):
    rng = np.random.default_rng(trans)
    a = jnp.asarray(_rand_c(rng, 30, 30))
    b = jnp.asarray(_rand_c(rng, 30) if k is None else _rand_c(rng, 30, k))
    lu, piv, perm = lax.linalg.lu(a)
    ours = lu_solve(lu, perm, b, trans)
    theirs = jax.scipy.linalg.lu_solve((lu, piv), b, trans)
    assert np.array_equal(np.asarray(ours), np.asarray(theirs))
    op = {0: a, 1: a.T, 2: a.conj().T}[trans]
    np.testing.assert_allclose(np.asarray(op @ ours), np.asarray(b), atol=1e-11)


def _sparse_system(rng, n=60, density=0.06):
    pat = rng.random((n, n)) < density
    np.fill_diagonal(pat, True)
    rows, cols = np.nonzero(pat)
    vals = _rand_c(rng, rows.size)
    vals[rows == cols] += 8.0  # diagonally dominant: static pivots are safe
    dense = np.zeros((n, n), complex)
    dense[rows, cols] = vals
    return rows, cols, vals, dense


@pytest.mark.parametrize("mode", ["scatter", "elementwise"])
@pytest.mark.parametrize("trans", [0, 1, 2])
def test_sparse_lu_solves(mode, trans):
    rng = np.random.default_rng(7)
    rows, cols, vals, dense = _sparse_system(rng)
    plan = SL.make_lu_plan(dense.shape[0], rows, cols)
    assert plan.n0 < plan.n  # has a dense root block
    f = SL.factor(plan, jnp.asarray(vals), mode)
    b = _rand_c(rng, dense.shape[0], 2)
    x = np.asarray(SL.solve(plan, f, jnp.asarray(b), trans, mode))
    op = {0: dense, 1: dense.T, 2: dense.conj().T}[trans]
    np.testing.assert_allclose(op @ x, b, atol=1e-12)
    piv, growth = SL.pivot_stats(plan, f, jnp.asarray(vals))
    assert float(piv) > 0 and np.isfinite(float(growth))


def test_set_at_and_add_at():
    x = jnp.asarray(_rand_c(np.random.default_rng(0), 4, 6))
    v = jnp.ones((4, 2), complex) * (2 + 3j)
    np.testing.assert_array_equal(np.asarray(C.set_at(x, np.array([5, 1]), v, 1)),
                                  np.asarray(x.at[:, np.array([5, 1])].set(v)))
    idx = np.array([0, 2, 2])
    np.testing.assert_array_equal(np.asarray(C.add_at(x, idx, jnp.ones((4, 3), complex), 1)),
                                  np.asarray(x.at[:, idx].add(1)))


def test_problem_scope_rejects_other_problems():
    with pytest.raises(NotImplementedError):
        dff.make_eval_core(object())


def test_bad_kind():
    with pytest.raises(ValueError):
        dff.make_eval_core(problem(42), kind="sparse")


@pytest.mark.slow
def test_health_screen_and_auto_kind():
    from differometor_fast.health import screen
    from dfbench.problems.uifo.uifo_problem import UIFOProblem
    rep = screen(problem(42), n_random=1, n_edge=1)
    assert rep["ok"] and rep["share_core"] and rep["backward"] < 1e-12, rep
    prob = UIFOProblem(size=3, topology_seed=42)
    dff.patch_uifo_problem(prob, "auto", screen_kwargs=dict(n_random=1, n_edge=1))
    assert prob._fast_info["kind"] == "root" and prob._fast_info["screen"]["ok"]
    with pytest.raises(RuntimeError):
        dff.patch_uifo_problem(prob)
