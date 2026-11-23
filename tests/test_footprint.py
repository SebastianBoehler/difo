"""The footprint options are bitwise neutral: trace sharing, the persistent compilation
cache, the dfbench reference memo and the share-core decision memo."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

import jax
import numpy as np
import pytest
from conftest import points, problem


def test_shared_toggle_returns_plain_function():
    from differometor_fast import _shared

    old = _shared.set_shared_traces(False)
    try:

        def f(x):
            return x

        assert _shared.shared("k", object(), f) is f
    finally:
        _shared.set_shared_traces(old)
    owner = object()
    assert _shared.shared("k", owner, lambda x: x) is _shared.shared("k", owner, lambda x: 2 * x)


def test_clear_caches():
    import differometor_fast as dff
    from differometor_fast import _cache, _fused, _shared

    _shared.shared("k", object(), lambda x: x)
    _cache._MEMO["k"] = True
    _fused._CONTEXTS["k"] = object()
    dff.clear_caches(jax_caches=False)
    assert not _shared._CACHE and not _cache._MEMO and not _fused._CONTEXTS


def test_memo_bool_disk(tmp_path):
    from differometor_fast import _cache

    calls = []

    def compute():
        calls.append(1)
        return True

    parts = [np.arange(3)]
    assert _cache.memo_bool("t", parts, compute, disk=tmp_path) is True
    _cache._MEMO.clear()
    assert _cache.memo_bool("t", parts, lambda: False, disk=tmp_path) is True  # read from disk
    assert len(calls) == 1 and len(list((tmp_path / "decisions").iterdir())) == 1


_CHILD = textwrap.dedent("""
    import json, sys
    import jax, jax.numpy as jnp
    import differometor_fast as dff
    dff.enable_compilation_cache(sys.argv[1])
    hits = []
    jax.monitoring.register_event_listener(lambda e, **k: hits.append(e) if "cache_hits" in e else None)
    f = jax.jit(lambda x: jnp.linalg.solve(x @ x.T + 3 * jnp.eye(4), jnp.sin(x[:, 0])))
    y = f(jnp.arange(16.0).reshape(4, 4) / 7)
    print(json.dumps(dict(hits=len(hits), y=[float(v).hex() for v in y])))
""")


def test_compilation_cache_hits_and_bits(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    runs = [
        json.loads(
            subprocess.run(
                [sys.executable, "-c", _CHILD, str(tmp_path)], capture_output=True, text=True, env=env, check=True
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        for _ in range(2)
    ]
    assert runs[0]["hits"] == 0 and runs[1]["hits"] >= 1
    assert runs[0]["y"] == runs[1]["y"]
    assert any((tmp_path / "xla").iterdir())


@pytest.mark.slow
def test_reference_memo_bitwise(tmp_path):
    """dfbench's own construction (``fast_build=False``) with its Voyager reference reused."""
    import dfbench.problems.uifo.uifo_problem as up

    import differometor_fast as dff
    from differometor_fast import _cache

    plain = problem(42)
    calls = []
    original = up.run_setups

    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)

    up.run_setups = counting
    try:
        first = dff.make_uifo_problem(size=3, topology_seed=42, reference_cache=tmp_path, fast_build=False)
        _cache._MEMO.clear()  # force the disk path
        second = dff.make_uifo_problem(size=3, topology_seed=42, reference_cache=tmp_path, fast_build=False)
        third = dff.make_uifo_problem(size=3, topology_seed=42, reference_cache="memory", fast_build=False)
    finally:
        up.run_setups = original
    assert len(calls) == 1 and up.run_setups is original
    for p in (first, second, third):
        assert np.array_equal(np.asarray(p._target_sensitivities), np.asarray(plain._target_sensitivities))
        assert np.asarray(p._target_sensitivities).dtype == np.asarray(plain._target_sensitivities).dtype


@pytest.mark.slow
def test_share_core_memo_same_decision(monkeypatch):
    """With the static proof disabled, the numerical guard decides and its memo is used."""
    import differometor_fast as dff
    from differometor_fast import _cache, _shareproof, uifo

    prob = problem(2026)
    vars(prob).pop("_fast_share_core", None)
    expect = uifo._share_check(prob, 3, 12345)
    monkeypatch.setattr(_shareproof, "same_s", lambda a, f: False)
    _cache._MEMO.clear()
    assert dff.can_share_core(prob) == expect
    vars(prob).pop("_fast_share_core", None)
    assert dff.can_share_core(prob) == expect  # in-process memo
    vars(prob).pop("_fast_share_core", None)


@pytest.mark.slow
def test_footprint_options_bitwise():
    """Trace sharing off/on and joint entry evaluation give the same bits as each other."""
    import differometor_fast as dff
    from differometor_fast import reference as R

    prob = problem(1428616627)
    pts = points(1428616627, prob)
    out = {}
    for name, kw in {"plain": dict(shared_traces=False), "default": {}, "joint": dict(joint_entries=True)}.items():
        core = dff.make_eval_core(prob, **kw)
        f = R.value_and_grad_x(prob, core)
        out[name] = [jax.device_get(f(pts[t])) for t in ("rand0", "edge0")]
        assert core.info["joint_entries"] == ("joint_entries" in kw)
        assert core.info["shared_traces"] == kw.get("shared_traces", True)
    ref = jax.tree_util.tree_leaves(out["plain"])
    for name in ("default", "joint"):
        for a, b in zip(ref, jax.tree_util.tree_leaves(out[name])):
            assert np.array_equal(np.asarray(a), np.asarray(b)), name


@pytest.mark.slow
def test_joint_entries_round3_bitwise():
    import differometor_fast as dff
    from differometor_fast import reference as R

    prob = problem(42)
    x = points(42, prob)["edge0"]
    got = [
        jax.device_get(R.value_and_grad_x(prob, dff.make_eval_core(prob, engine="r3-root96", joint_entries=j))(x))
        for j in (False, True)
    ]
    for a, b in zip(*(jax.tree_util.tree_leaves(g) for g in got)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.slow
def test_eval_entries_many_bitwise():
    import jax.numpy as jnp
    from differometor.utils import sigmoid_bounding

    from differometor_fast import _engine as E
    from differometor_fast._entries import eval_entries, eval_entries_many

    prob = problem(2026)
    x = sigmoid_bounding(jnp.asarray(np.random.default_rng(1).normal(0, 2, prob.n_params)), prob.bounds)
    jobs = []
    for d in (prob._q_arrays, prob._ampl_arrays, prob._freq_arrays):
        pc, _, epc, _ = E.carrier_inputs(dict(d), x)
        ps, eps, _ = E.signal_inputs(dict(d), pc)
        jobs += [(epc, pc), (eps, ps), (E.noise_plan(dict(d))[0], ps)]
    many = jax.jit(lambda: eval_entries_many(jobs))()
    one = jax.jit(lambda: [eval_entries(p, q) for p, q in jobs])()
    for a, b in zip(many, one):
        assert a.shape == b.shape and np.array_equal(np.asarray(a), np.asarray(b))


_LOWER = textwrap.dedent("""
    import hashlib, sys
    import jax, jax.numpy as jnp
    import differometor_fast as dff
    p = dff.make_uifo_problem(size=3, topology_seed=42, reference_cache=sys.argv[1], fast_build=False)
    p._fast_share_core = True
    dff.patch_uifo_problem(p)
    f = jax.jit(jax.vmap(lambda x: p.objective_function_aux(x)[0]))
    print(hashlib.sha256(f.lower(jnp.zeros((1, p.n_params))).as_text().encode()).hexdigest())
""")


@pytest.mark.slow
def test_lowering_independent_of_hash_seed(tmp_path):
    """differometor orders duplicate noise entries by string hash; the program must not
    depend on it, or the persistent compilation cache misses between processes."""
    pytest.importorskip("dfbench")  # the subprocess builds a UIFO problem
    shas = []
    for seed in ("1", "2"):
        env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONHASHSEED=seed)
        p = subprocess.run(
            [sys.executable, "-c", _LOWER, str(tmp_path)], capture_output=True, text=True, env=env, check=True
        )
        shas.append(p.stdout.strip().splitlines()[-1])
    assert shas[0] == shas[1]


def test_bench_startup_script_parses():
    root = pathlib.Path(__file__).resolve().parents[1]
    p = subprocess.run(
        [sys.executable, str(root / "scripts" / "bench_startup.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--options" in p.stdout
