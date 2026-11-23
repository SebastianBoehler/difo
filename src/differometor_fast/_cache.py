"""Startup caches: none of them change a single bit of any result.

* ``enable_compilation_cache(path)`` turns on JAX's persistent compilation cache, so a
  topology, grid and batch shape compiled once (in any process) loads its executable
  from disk instead of recompiling.  It also caches the hundreds of small eager-op
  compilations made by dfbench's problem construction and by the share-core guard.
* ``reference_cache``: dfbench's ``UIFOProblem.__init__`` simulates the three Voyager
  reference setups eagerly (op by op) on every construction, although the result depends
  only on the frequency grid.  ``reusing_reference()`` memoises that ``run_setups`` call
  in process and, optionally, on disk, keyed by the setups, the frequencies and the
  package versions.  A hit returns the stored output of the original call.
* ``memo_bool``: a small on-disk memo for build-time decisions (the share-core guard).

Cache directory: ``$DFF_CACHE_DIR``, else ``~/.cache/differometor_fast``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import sys

import numpy as np

from ._lazy import jax
from ._lru import LRU

_MEMO = LRU(32)
_DEFAULTS = {"reference": False}


def cache_dir(path=None) -> pathlib.Path:
    p = path or os.environ.get("DFF_CACHE_DIR") or pathlib.Path.home() / ".cache" / "differometor_fast"
    return pathlib.Path(p).expanduser()


def _versions():
    import differometor

    from . import __version__

    return [__version__, getattr(differometor, "__version__", "?"), jax.__version__, jax.default_backend()]


def enable_compilation_cache(path=None, min_compile_time_secs=0.0):
    """Persistent XLA compilation cache under ``cache_dir(path) / "xla"``; returns the path.
    Executables are stored as compiled, so results are bitwise those of a fresh compile.
    By default the cache keeps up to 256 MiB. JAX's cache size setting can override this."""
    d = cache_dir(path) / "xla"
    d.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(d))
    limit = "jax_compilation_cache_max_size"
    if limit.upper() not in os.environ and jax.config.values.get(limit) == -1:
        jax.config.update(limit, 256 * 1024 * 1024)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    try:  # the cache object is created on first use; re-create it for a new directory
        from jax._src import compilation_cache as cc

        cc.reset_cache()
    except Exception:  # pragma: no cover - private API moved
        pass
    return d


def enable_startup_caches(path=None):
    """``enable_compilation_cache(path)`` and the on-disk reference memo as the default
    for ``make_uifo_problem`` / ``make_fast_problem``.  Returns the cache directory."""
    enable_compilation_cache(path)
    _DEFAULTS["reference"] = str(cache_dir(path))
    return cache_dir(path)


def default_reference_cache():
    return _DEFAULTS["reference"]


def _key(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(str((p.dtype.str, p.shape)).encode())
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(repr(p).encode())
        h.update(b"\0")
    return h.hexdigest()[:32]


def _setup_fingerprint(setup):
    return repr((list(setup.nodes(data=True)), list(setup.edges(data=True))))


def _save(path, results):
    """Pickle the results with JAX arrays as (marker, numpy array); other leaves as they are."""
    import pickle

    enc = [tuple(("jax", np.asarray(a)) if isinstance(a, jax.Array) else ("py", a) for a in res) for res in results]
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(enc, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, path)


def _load(path):
    import pickle

    import jax.numpy as jnp

    enc = pickle.loads(path.read_bytes())  # our own cache file, written by _save
    return [tuple(jnp.asarray(v) if tag == "jax" else v for tag, v in res) for res in enc]


@contextlib.contextmanager
def reusing_reference(disk=None):
    """Within the block, dfbench's ``uifo_problem.run_setups`` is memoised (see module doc).
    ``disk``: a cache directory (``True`` for the default one) or None for in-process only."""
    import dfbench.problems.uifo.uifo_problem as up

    original = up.run_setups
    root = None if not disk else cache_dir(None if disk is True else disk) / "reference"

    def run_setups(setups, frequencies):
        f = np.asarray(frequencies)
        key = _key("run_setups", _versions(), [_setup_fingerprint(s) for s in setups], f)
        hit = _MEMO.get(key)
        if hit is not None:
            return list(hit)
        path = root / f"{key}.pkl" if root is not None else None
        if path is not None and path.exists():
            out = _load(path)
        else:
            out = original(setups, frequencies)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                _save(path, out)
        _MEMO[key] = tuple(out)
        return list(out)

    up.run_setups = run_setups
    try:
        yield
    finally:
        up.run_setups = original


def memo_bool(name, parts, compute, disk=None):
    """``compute()`` (a bool) memoised in process and, when ``disk`` is set, on disk."""
    key = _key(name, _versions(), *parts)
    hit = _MEMO.get(key)
    if hit is not None:
        return hit
    path = cache_dir(None if disk is True else disk) / "decisions" / f"{key}.json" if disk else None
    if path is not None and path.exists():
        val = bool(json.loads(path.read_text())["value"])
    else:
        val = bool(compute())
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"name": name, "value": val}))
    _MEMO[key] = val
    return val


def clear_caches(jax_caches=True):
    """Drop cached simulation plans, shared traces, and reference and decision memos.

    Also clear JAX's in-process caches if JAX is loaded and ``jax_caches`` is true.
    Cores built earlier keep their own plans. On-disk caches are kept."""
    _MEMO.clear()
    for name, attr in (
        ("_engine", "_LU_PLANS"),
        ("_engine3", "_PLANS"),
        ("_fused", "_CONTEXTS"),
        ("_host", "_FRONTS"),
        ("_shared", "_CACHE"),
    ):
        module = sys.modules.get(f"{__package__}.{name}")
        if module is not None:
            getattr(module, attr).clear()
    if jax_caches and "jax" in sys.modules:
        jax.clear_caches()
