"""Process startup settings, applied before any JAX device query."""

from __future__ import annotations

import inspect
import os
import warnings
from importlib.util import find_spec

import jax
from jax._src import xla_bridge
from jax._src.lib import version as jaxlib_version

_ASYNC_DISPATCH = "jax_cpu_enable_async_dispatch"
_profile = "default"
_requested = "default"
_host_entries = False
_fused = False
_synchronous_cpu_configured = False
_cold_level_mode = "loop"


def _cpu_compiler_flags() -> bool:
    # Backend optimization level is process-wide. Leave it alone when JAX may
    # select an accelerator. JAX_PLATFORMS=cpu also works on accelerator hosts.
    platforms = jax.config.jax_platforms or jax.config.values.get("jax_platform_name")
    if platforms:
        return platforms == "cpu"
    return not (find_spec("jax_plugins") or find_spec("libtpu") or os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"))


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _merge_flags() -> None:
    flags = {"--xla_backend_optimization_level": "0"}
    # JAXlib 0.9 and 0.10 support the faster-to-compile legacy CPU emitters.
    # Newer XLA builds can abort on this flag, so limit it to those series.
    if jaxlib_version < (0, 11):
        flags["--xla_cpu_use_fusion_emitters"] = "false"
    # XLA splits each CPU program into 32 LLVM modules to compile them in parallel.
    # With one or two CPUs the split and module clones only add compile time.
    if _available_cpus() <= 2:
        flags["--xla_cpu_parallel_codegen_split_count"] = "1"
    current = os.environ.get("XLA_FLAGS", "")
    # XLA accepts a file path in place of a flag string.
    if current.strip() and not current.lstrip().startswith("-"):
        warnings.warn("Cold profile skipped XLA flags because XLA_FLAGS points to a file.", stacklevel=3)
        return
    import shlex  # only when merging flags

    specified = {token.partition("=")[0] for token in shlex.split(current)}
    missing = [f"{flag}={value}" for flag, value in flags.items() if flag not in specified]
    if missing:
        os.environ["XLA_FLAGS"] = " ".join(filter(None, (current, *missing)))


def configure(*, profile: str) -> None:
    """Select ``default``, ``cold`` or ``cold-host`` for future traces in this process.

    ``cold-fused`` (experimental) runs the whole simulation and its reverse pass as two NumPy
    host callbacks, so the traced programs hold a few equations.

    ``cold-host`` is ``cold`` plus NumPy evaluation of the optical entries on the host with a
    hand-written reverse pass (first-order reverse mode only; no ``jax.jvp``, no Hessian-vector
    products).

    Select cold before JAX initializes its backend for faster CPU compilation
    and synchronous CPU dispatch. Previously traced functions retain their
    compiled program. XLA startup settings last for the life of the backend.
    """
    global _profile, _requested, _host_entries, _fused, _synchronous_cpu_configured, _cold_level_mode
    if profile not in ("default", "cold", "cold-host", "cold-fused"):
        raise ValueError(f"profile must be 'default', 'cold', 'cold-host' or 'cold-fused', got {profile!r}")
    if profile == _requested:
        return
    base = "cold" if profile.startswith("cold") else "default"
    _requested = profile
    _host_entries = profile in ("cold-host", "cold-fused")
    _fused = profile == "cold-fused"
    if base == _profile:
        return
    if base == "cold":
        callback = getattr(jax, "pure_callback", None)
        batchable = callback is not None and "vmap_method" in inspect.signature(callback).parameters
        # The existing callback kernels broadcast over sweep rows and outer vmap
        # axes. Without this JAX batching API, use the callback-free level loop.
        can_configure_host = batchable and _ASYNC_DISPATCH in jax.config.values
        if xla_bridge.backends_are_initialized():
            warnings.warn(
                "JAX backend already initialized. Cold profile skipped its XLA flags. "
                "Set DIFFEROMETOR_FAST_PROFILE=cold before the first JAX device query or computation "
                "to enable them and synchronous CPU dispatch.",
                stacklevel=2,
            )
        elif _cpu_compiler_flags():
            _merge_flags()
            if can_configure_host:
                jax.config.update(_ASYNC_DISPATCH, False)
                _synchronous_cpu_configured = True
        _cold_level_mode = "host" if can_configure_host and _synchronous_cpu_configured else "loop"
    _profile = base


def cold_level_mode(backend: str) -> str | None:
    return _cold_level_mode if _profile == "cold" and backend == "cpu" else None


def host_entries_enabled() -> bool:
    return _host_entries and _profile == "cold"


def fused_enabled() -> bool:
    """``cold-fused``: simulate is one NumPy host callback and its VJP another (CPU only)."""
    return _fused and host_entries_enabled() and _cold_level_mode == "host" and jax.default_backend() == "cpu"


def numpy_build() -> bool:
    return _profile == "cold"


def static_gathers() -> bool:
    # One gather equation per static-index take; the default profile keeps its programs.
    return _profile == "cold"


def gather_transposes() -> bool:
    # Static takes and segment sums whose transposes are gathers (_static_index): without
    # the CPU fusion emitters every scatter is a serial loop. The default profile keeps its programs.
    return use_cold_components()


def use_cold_components() -> bool:
    return _profile == "cold" and jax.default_backend() == "cpu"
