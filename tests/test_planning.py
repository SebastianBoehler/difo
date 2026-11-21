"""Build-time planning helpers: identical results to the straightforward NumPy loops."""

import numpy as np

from differometor_fast._indexing import cross_pairs
from differometor_fast._sparselu import min_degree_order, symbolic_fill


def _reference_min_degree(pattern):
    n = pattern.shape[0]
    g = pattern | pattern.T
    np.fill_diagonal(g, False)
    alive = np.ones(n, bool)
    order = []
    for _ in range(n):
        v = int(np.argmin(np.where(alive, g.sum(1), n + 1)))
        order.append(v)
        nb = np.nonzero(g[v])[0]
        g[np.ix_(nb, nb)] = True
        g[nb, nb] = False
        g[v, :] = False
        g[:, v] = False
        alive[v] = False
    return np.array(order, np.int64)


def test_min_degree_order_matches_dense_reference():
    rng = np.random.default_rng(7)
    for _ in range(100):
        n = int(rng.integers(0, 150))
        pattern = rng.random((n, n)) < rng.random() * 0.08
        assert np.array_equal(min_degree_order(pattern), _reference_min_degree(pattern))


def _reference_fill(pattern):
    a = pattern.copy()
    for k in range(a.shape[0]):
        r = np.nonzero(a[k + 1 :, k])[0] + k + 1
        c = np.nonzero(a[k, k + 1 :])[0] + k + 1
        if r.size and c.size:
            a[np.ix_(r, c)] = True
    return a


def test_symbolic_fill_matches_dense_reference():
    rng = np.random.default_rng(8)
    for _ in range(100):
        n = int(rng.integers(0, 150))
        pattern = rng.random((n, n)) < rng.random() * 0.08
        np.fill_diagonal(pattern, True)
        assert np.array_equal(symbolic_fill(pattern), _reference_fill(pattern))


def test_cross_pairs_matches_loop():
    rng = np.random.default_rng(9)
    for _ in range(50):
        size = int(rng.integers(1, 30))
        a, b = np.sort(rng.choice(500, rng.integers(0, 60), replace=False)), rng.integers(0, 900, rng.integers(0, 60))
        a_key, b_key = rng.integers(0, size, a.size), rng.integers(0, size, b.size)
        p1, p2 = [], []
        for k in range(size):
            x, y = a[a_key == k], b[b_key == k]
            p1.extend(np.repeat(x, y.size))
            p2.extend(np.tile(y, x.size))
        got = cross_pairs(a, a_key, b, b_key, size)
        assert np.array_equal(got[0], np.array(p1, np.int64)) and np.array_equal(got[1], np.array(p2, np.int64))
