"""Trace sharing: repeated sub-graphs traced once.

One ``value_and_grad`` of the UIFO objective calls the level-scheduled sparse triangular
solve 18 times with the same plan and shapes (signal, adjoint, refinement steps and their
transposes), and JAX re-traces, re-batches and re-differentiates every unrolled call.
``shared(key, fn)`` returns ``fn`` wrapped in a cached ``jax.jit``: a nested jit is traced
once per argument signature, and its batching and JVP rules are memoised, so the outer
trace processes one equation per call instead of hundreds.  XLA inlines nested calls
before optimisation, so the compiled program is the same computation.

Enabled by default (``set_shared_traces(False)`` restores plain inline tracing); the
bit-for-bit baseline test covers the default path.
"""

from __future__ import annotations

import contextlib

from ._lazy import jax
from ._lru import LRU

_STATE = {"enabled": True}
_CACHE = LRU(128)


def set_shared_traces(enabled: bool) -> bool:
    """Turn trace sharing on or off for cores traced afterwards; returns the old value."""
    old = _STATE["enabled"]
    _STATE["enabled"] = bool(enabled)
    return old


def shared_traces_enabled() -> bool:
    return _STATE["enabled"]


@contextlib.contextmanager
def tracing_with(enabled):
    """Trace the block with sharing ``enabled`` (None: leave the global setting)."""
    if enabled is None:
        yield
        return
    old = set_shared_traces(enabled)
    try:
        yield
    finally:
        set_shared_traces(old)


def shared(key, owner, fn):
    """``fn`` (a function of arrays only) under a jit cached by (key, id(owner)).

    ``owner`` is the static plan the function closes over; it is kept alive by the cache
    so its id cannot be reused."""
    if not _STATE["enabled"]:
        return fn
    k = (key, id(owner))
    hit = _CACHE.get(k)
    if hit is None or hit[0] is not owner:
        hit = _CACHE[k] = (owner, jax.jit(fn))
    return hit[1]
