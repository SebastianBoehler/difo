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
    runs = [json.loads(subprocess.run([sys.executable, "-c", _CHILD, str(tmp_path)], capture_output=True,
                                      text=True, env=env, check=True).stdout.strip().splitlines()[-1])
            for _ in range(2)]
    assert runs[0]["hits"] == 0 and runs[1]["hits"] >= 1
    assert runs[0]["y"] == runs[1]["y"]
    assert any((tmp_path / "xla").iterdir())


@pytest.mark.slow
def test_reference_memo_bitwise(tmp_path):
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
        first = dff.make_uifo_problem(size=3, topology_seed=42, reference_cache=tmp_path)
        _cache._MEMO.clear()  # force the disk path
        second = dff.make_uifo_problem(size=3, topology_seed=42, reference_cache=tmp_path)
        third = dff.make_uifo_problem(size=3, topology_seed=42, reference_cache="memory")
    finally:
        up.run_setups = original
    assert len(calls) == 1 and up.run_setups is original
    for p in (first, second, third):
        assert np.array_equal(np.asarray(p._target_sensitivities), np.asarray(plain._target_sensitivities))
        assert np.asarray(p._target_sensitivities).dtype == np.asarray(plain._target_sensitivities).dtype


@pytest.mark.slow
def test_share_core_memo_same_decision():
    import differometor_fast as dff
    from differometor_fast import _cache, uifo
    prob = problem(2026)
    vars(prob).pop("_fast_share_core", None)
    expect = uifo._share_check(prob, 3, 12345)
    _cache._MEMO.clear()
    assert dff.can_share_core(prob) == expect
    vars(prob).pop("_fast_share_core", None)
    assert dff.can_share_core(prob) == expect  # in-process memo


@pytest.mark.slow
def test_shared_traces_bitwise():
    import differometor_fast as dff
    from differometor_fast import reference as R
    from differometor_fast import _shared
    prob = problem(1428616627)
    pts = points(1428616627, prob)
    out = {}
    for flag in (False, True):
        old = _shared.set_shared_traces(flag)
        try:
            f = R.value_and_grad_x(prob, dff.make_eval_core(prob))
            out[flag] = [jax.device_get(f(pts[t])) for t in ("rand0", "edge0")]
        finally:
            _shared.set_shared_traces(old)
    for a, b in zip(jax.tree_util.tree_leaves(out[False]), jax.tree_util.tree_leaves(out[True])):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_bench_startup_script_parses():
    root = pathlib.Path(__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, str(root / "scripts" / "bench_startup.py"), "--help"],
                       capture_output=True, text=True, check=True)
    assert "--options" in p.stdout
