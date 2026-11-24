"""Fast unit tests: LU-solve wrapper, sparse LU, indexing helpers, scope checks, health screen."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import problem
from jax import lax

import difo
from difo import _indexing as C
from difo import _sparselu as SL
from difo._linalg import lu_solve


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


@pytest.mark.parametrize("mode", ["scatter", "elementwise", "loop", "host"])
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


@pytest.mark.parametrize("trans", [0, 1, 2])
def test_host_solve_without_root_block(trans):
    """A bidiagonal pattern fills no dense tail, so the host form has an empty root."""
    rng = np.random.default_rng(11)
    n = 12
    rows = np.concatenate([np.arange(n), np.arange(1, n)])
    cols = np.concatenate([np.arange(n), np.arange(n - 1)])
    vals = _rand_c(rng, rows.size) + 8.0 * (rows == cols)
    dense = np.zeros((n, n), complex)
    dense[rows, cols] = vals
    plan = SL.make_lu_plan(n, rows, cols)
    assert plan.n0 == plan.n
    b = _rand_c(rng, 3, n, 2)
    x = jax.vmap(lambda v, rhs: SL.solve(plan, SL.factor(plan, v, "host"), rhs, trans, "host"))(
        jnp.asarray(np.broadcast_to(vals, (3, vals.size))), jnp.asarray(b)
    )
    op = {0: dense, 1: dense.T, 2: dense.conj().T}[trans]
    np.testing.assert_allclose(np.einsum("ij,bjk->bik", op, np.asarray(x)), b, atol=1e-12)
    piv, growth = SL.pivot_stats(plan, SL.factor(plan, jnp.asarray(vals), "host"), jnp.asarray(vals))
    assert float(piv) > 0 and np.isfinite(float(growth))


def test_host_pivot_stats_match_scatter():
    """The host form inverts the root block; pivot_stats factors it with a NumPy LU."""
    rng = np.random.default_rng(5)
    rows, cols, vals, dense = _sparse_system(rng)
    plan = SL.make_lu_plan(dense.shape[0], rows, cols)
    v = jnp.asarray(vals[None] * (1 + 0.1 * rng.random((3, 1))))
    stats = {
        m: jax.jit(jax.vmap(lambda x, m=m: SL.pivot_stats(plan, SL.factor(plan, x, m), x)))(v)
        for m in ("scatter", "host")
    }
    for got, want in zip(stats["host"], stats["scatter"]):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12)


@pytest.mark.parametrize("mode", ["loop", "host"])
def test_level_forms_match_scatter_batched(mode):
    """loop / host: same factors and solves as scatter under jit and vmap (to round-off)."""
    rng = np.random.default_rng(3)
    rows, cols, vals, dense = _sparse_system(rng, n=80, density=0.05)
    plan = SL.make_lu_plan(dense.shape[0], rows, cols)
    vals = jnp.asarray(vals[None] * (1 + 0.1 * rng.random((4, 1))))
    b = jnp.asarray(_rand_c(rng, 4, dense.shape[0], 3))

    def run(m, trans):
        def one(v, rhs):
            return SL.solve(plan, SL.factor(plan, v, m), rhs, trans, m)

        return np.asarray(jax.jit(jax.vmap(one))(vals, b))

    for trans in (0, 1, 2):
        np.testing.assert_allclose(run(mode, trans), run("scatter", trans), rtol=1e-12, atol=0)


@pytest.mark.parametrize("mode", ["loop", "host"])
def test_engine_level_forms_match_scatter(mode):
    """Value and gradient of a Voyager sensitivity proxy agree across level forms."""
    from differometor import run_build_step, setups

    setup, pairs = setups.voyager("space_modulation")
    freqs = jnp.asarray(np.geomspace(20, 5000, 12)[None])
    arrays, *_ = run_build_step(setup, [("f", "frequency")], freqs, pairs)
    arrays = {k: v for k, v in arrays.items() if k != "optimized_parameters"}
    x = difo.initial_parameters(arrays).real

    def loss(x):
        _, _, noise = difo.fast_simulate(**arrays, optimized_parameters=x)
        return jnp.mean(jnp.log(noise))

    out = {}
    for m in ("scatter", mode):
        with SL.level_mode_as(m):
            out[m] = jax.device_get(jax.jit(jax.value_and_grad(loss))(x))
    assert abs(out[mode][0] - out["scatter"][0]) <= 1e-12 * abs(out["scatter"][0])
    np.testing.assert_allclose(out[mode][1], out["scatter"][1], rtol=1e-8, atol=1e-12 * np.abs(out["scatter"][1]).max())


def test_direct_entries_match_vmapped():
    """set_direct_entries: same simulate outputs as vmap, without changing differometor."""
    import differometor.components as components
    from differometor import run_build_step, setups

    from difo import _entries

    standardize = components.standardize_output
    setup, pairs = setups.voyager("frequency_modulation")
    freqs = jnp.asarray(np.geomspace(20, 5000, 7)[None])
    arrays, *_ = run_build_step(setup, [("f", "frequency")], freqs, pairs)
    arrays = {k: v for k, v in arrays.items() if k != "optimized_parameters"}
    x = difo.initial_parameters(arrays).real

    def loss(x):
        _, signal, noise = difo.fast_simulate(**arrays, optimized_parameters=x)
        return jnp.mean(jnp.log(noise / jnp.abs(signal).max(0)))

    assert not _entries.direct_entries_enabled()  # default profile
    out = {}
    for direct in (False, True):
        old = _entries.set_direct_entries(direct)
        try:
            out[direct] = jax.device_get(jax.jit(jax.value_and_grad(loss))(x))
        finally:
            _entries.set_direct_entries(old)
    assert components.standardize_output is standardize
    np.testing.assert_allclose(out[True][0], out[False][0], rtol=1e-14)
    np.testing.assert_allclose(out[True][1], out[False][1], rtol=1e-12, atol=1e-14 * np.abs(out[False][1]).max())


def test_direct_entries_cover_differometor_and_cold_functions():
    from differometor.components import FUNCTIONS

    from difo import _entries
    from difo._components import COLD_FUNCTIONS

    for function in {*FUNCTIONS, *COLD_FUNCTIONS}:
        assert _entries._column_function(function) is not None, function.__name__
        assert _entries._columns_ok(function, 7), function.__name__


def _reducing_component(parameters):
    from differometor.components import standardize_output

    return standardize_output([parameters[0] - jnp.sum(jnp.array([parameters[0], parameters[1]]))])


def _scalar_only_component(parameters):
    from differometor.components import standardize_output

    return standardize_output([jnp.array([parameters[0], 1.0])[1] * parameters[1]])


@pytest.mark.parametrize("function", [_reducing_component, _scalar_only_component])
def test_direct_entries_fall_back_to_vmap(monkeypatch, function):
    from difo import _entries

    monkeypatch.setattr(_entries, "used_inputs", lambda g, n: (True,) * n)
    assert _entries._columns_ok(function, 2) == (function is _scalar_only_component)
    src = jnp.asarray(np.random.default_rng(0).normal(size=(3, 5)))
    fii = np.array([[0, 1], [2, 3], [4, 0]])
    got = _entries._evaluate(function, 0, src, fii, True)
    expected = jax.vmap(jax.vmap(function))(src[:, fii])
    assert np.array_equal(np.asarray(got), np.asarray(expected))


_HOST_REPEAT = """
import os
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:1])
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_cpu_enable_async_dispatch", False)
import difo
from differometor import run_build_step, setups
from difo import _sparselu as SL
setup, pairs = setups.voyager("space_modulation")
arrays, *_ = run_build_step(setup, [("f", "frequency")], jnp.asarray(np.geomspace(20, 5000, 5)[None]), pairs)
arrays = {k: v for k, v in arrays.items() if k != "optimized_parameters"}
x = difo.initial_parameters(arrays).real
outs = []
with SL.level_mode_as("host"):
    for i in range(3):
        f = jax.jit(jax.value_and_grad(lambda x, i=i: (i + 1) * jnp.mean(jnp.log(difo.fast_simulate(**arrays, optimized_parameters=x)[2]))))
        outs.append(f(x))  # not blocked: the next iteration traces and compiles meanwhile
        outs.append(f(x * (1 + 1e-9)))
jax.block_until_ready(outs)
assert all(np.isfinite(np.asarray(v)).all() for out in outs for v in out)
print("ok")
"""


def test_host_callbacks_repeat_without_deadlock():
    """Host-form executables run back to back while the next program is traced and
    compiled, on one CPU, with synchronous CPU dispatch (as the cold profile sets it)."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, JAX_PLATFORMS="cpu")
    out = subprocess.run([sys.executable, "-c", _HOST_REPEAT], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-2000:]


def test_set_at_and_add_at():
    x = jnp.asarray(_rand_c(np.random.default_rng(0), 4, 6))
    v = jnp.ones((4, 2), complex) * (2 + 3j)
    np.testing.assert_array_equal(
        np.asarray(C.set_at(x, np.array([5, 1]), v, 1)), np.asarray(x.at[:, np.array([5, 1])].set(v))
    )
    idx = np.array([0, 2, 2])
    np.testing.assert_array_equal(
        np.asarray(C.add_at(x, idx, jnp.ones((4, 3), complex), 1)), np.asarray(x.at[:, idx].add(1))
    )


def test_problem_scope_rejects_other_problems():
    with pytest.raises(NotImplementedError):
        difo.make_eval_core(object())


def test_bad_kind():
    with pytest.raises(ValueError):
        difo.make_eval_core(problem(42), kind="sparse")


@pytest.mark.slow
def test_health_screen_and_auto_kind():
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    from difo.health import screen

    rep = screen(problem(42), n_random=1, n_edge=1)
    assert rep["ok"] and rep["share_core"] and rep["backward"] < 1e-12, rep
    prob = UIFOProblem(size=3, topology_seed=42)
    difo.patch_uifo_problem(prob, "auto", screen_kwargs=dict(n_random=1, n_edge=1))
    assert prob._fast_info["kind"] == "root" and prob._fast_info["screen"]["ok"]
    with pytest.raises(RuntimeError):
        difo.patch_uifo_problem(prob)


@pytest.mark.parametrize("bad", ["backward", "growth", "pivot"])
def test_health_screen_flags_nan(monkeypatch, bad):
    """Python's max(0.0, nan) is 0.0: a NaN reading must fail the screen, not vanish."""
    import types

    from difo import health, uifo

    nan = float("nan")
    readings = {"backward": (nan, 1.0, 1e-3), "growth": (1e-16, nan, 1e-3), "pivot": (1e-16, 1.0, nan)}[bad]
    bwd, growth, piv = readings
    monkeypatch.setattr(health, "backward_probe", lambda *a: lambda z: {"q": (bwd, 0.0)})
    monkeypatch.setattr(health, "pivot_health", lambda *a: lambda z: {"q": (piv, growth)})
    monkeypatch.setattr(uifo, "can_share_core", lambda problem: True)
    rep = health.screen(types.SimpleNamespace(n_params=3, bounds=None), n_random=2, n_edge=0)
    assert not rep["ok"], rep


@pytest.mark.parametrize(
    "shape, axis, ishape",
    [
        ((7, 9), 1, (4,)),
        ((7, 9), 0, (3,)),
        ((5, 6, 2), 1, (2, 3)),
        ((5, 6, 2), -1, (3,)),
        ((8,), 0, ()),
        ((5, 6), 1, (0,)),
    ],
)
def test_static_gather_matches_indexing(monkeypatch, shape, axis, ishape):
    from difo import _profile

    rng = np.random.default_rng(len(shape) + axis)
    x = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    idx = rng.integers(-shape[axis], shape[axis], size=ishape)

    def reference(x):
        return x.at[C._ix(axis % x.ndim, idx)].get(mode="promise_in_bounds")

    monkeypatch.setattr(_profile, "static_gathers", lambda: True)
    eqns = [e.primitive.name for e in jax.make_jaxpr(lambda x: C.take(x, idx, axis))(x).jaxpr.eqns]
    assert eqns == ["gather"]
    assert np.array_equal(C.take(x, idx, axis), reference(x))
    grad = jax.grad(lambda x: jnp.sum(jnp.abs(C.take(x, idx, axis)) ** 2))(x.real)
    assert np.array_equal(grad, jax.grad(lambda x: jnp.sum(jnp.abs(reference(x)) ** 2))(x.real))
