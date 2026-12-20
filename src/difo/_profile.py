"""Process startup settings, applied before any JAX device query.

JAX is imported on demand: selecting a ``cold`` profile needs it, the default profile does not.
"""

from __future__ import annotations

import os
import warnings
from functools import cache
from importlib.util import find_spec

from ._lazy import jax, loaded, ready

_ASYNC_DISPATCH = "jax_cpu_enable_async_dispatch"
_PROFILES = ("auto", "default", "jax", "cold", "cold-host", "cold-fused")
_profile = "default"
_requested = "auto"
_host_entries = False
_fused = False
_synchronous_cpu_configured = False
_cold_level_mode = "loop"
_eager = None
_build = "numpy"
_device = "auto"
_gpu = None
_legacy_model = False  # tests only: see _testing.legacy_model


def _cpu_compiler_flags() -> bool:
    # Backend optimization level is process-wide. Leave it alone when JAX may
    # select an accelerator. JAX_PLATFORMS=cpu also works on accelerator hosts.
    platforms = jax.config.jax_platforms or jax.config.values.get("jax_platform_name")
    if platforms:
        return platforms == "cpu"
    return not _accelerator_plugins()


@cache
def _accelerator_plugins():
    return bool(
        find_spec("jax_plugins")
        or find_spec("jax_metal")
        or find_spec("libtpu")
        or os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS")
    )


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _merge_flags() -> None:
    from jax._src.lib import version as jaxlib_version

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


def configure(
    *,
    profile: str | None = None,
    eager: str | None = None,
    build: str | None = None,
    device: str | None = None,
    threads: int | str | None = None,
    chunk_size: int | str | None = None,
) -> None:
    """Process-wide options; ``None`` keeps a setting.

    profile: ``auto`` (default), ``default``, ``jax``, ``cold``, ``cold-host`` or
        ``cold-fused`` for future traces.

        ``auto`` chooses a device for concrete calls and preserves JAX transform placement.
        ``default`` uses the native CPU engine when available and the JAX engine otherwise.
        ``jax`` selects the JAX engine for all calls.

        ``cold-fused`` enables fused host callbacks with the cold compiler settings and can
        use either the C++ or NumPy kernel.

        ``cold-host`` is ``cold`` plus NumPy evaluation of the optical entries on the host with
        a hand-written reverse pass (first-order reverse mode only; no ``jax.jvp``, no
        Hessian-vector products).

        Select cold before JAX initializes its backend for faster CPU compilation
        and synchronous CPU dispatch. Previously traced functions retain their
        compiled program. XLA startup settings last for the life of the backend.

    eager: automatically uses the native kernel for eligible concrete CPU calls under
        ``default``. ``"host"`` also allows the NumPy host kernel. ``"jax"`` runs the JAX
        engine eagerly. ``"auto"`` restores the default. Calls under ``jit``, ``grad`` or
        ``vmap`` are unaffected.

    build: ``"numpy"`` (default) runs the builder with NumPy; ``"jax"`` runs it with eager
        JAX (slower: one small compilation per operation and shape).

    device: ``"auto"`` (default), ``"cpu"``, ``"metal"`` or ``"gpu"``. ``"gpu"`` keeps every ``simulate``
        call in JAX (no host route, no host callbacks) and places the inputs on the first GPU;
        without a GPU backend it warns once and behaves like ``"auto"``. ``"metal"`` uses the
        Apple GPU for sparse signal and noise solves with CPU refinement. See docs/gpu.md.

    threads and chunk_size: positive integer overrides for native workers and concrete
        batch size. ``"auto"`` restores hardware-based sizing. ``None`` keeps the setting.
    """
    global _eager, _build
    for name, value, choices in (
        ("eager", eager, ("auto", "host", "jax")),
        ("build", build, ("numpy", "jax")),
        ("device", device, ("auto", "cpu", "gpu", "metal")),
    ):
        if value is not None and value not in choices:
            raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    if (device or _device) == "metal":
        if (profile or _requested) == "jax" or (eager or _eager) == "jax":
            raise ValueError("Metal cannot be combined with a JAX-only profile or eager setting")
        from .metal.bridge import device_name

        device_name()
    workers = threads is not None or chunk_size is not None
    if workers:
        from . import _hardware

        threads = _hardware.positive_setting("threads", threads)
        chunk_size = _hardware.positive_setting("chunk_size", chunk_size)
    if profile is not None:
        _configure_profile(profile)
    if eager is not None:
        _eager = None if eager == "auto" else eager
    if build is not None:
        _build = build
    if device is not None and device != _device:
        _configure_device(device)
    if workers:
        _hardware.configure(threads, chunk_size)


def profile():
    return _requested


def automatic_device():
    return _device == "auto" and _requested == "auto" and _eager is None


def _configure_profile(profile: str) -> None:
    global _profile, _requested, _host_entries, _fused, _synchronous_cpu_configured, _cold_level_mode
    if profile not in _PROFILES:
        raise ValueError(f"profile must be one of {_PROFILES}, got {profile!r}")
    if profile == _requested:
        return
    base = "cold" if profile.startswith("cold") else "default"
    if base == "cold":
        ready()
    _requested = profile
    _host_entries = profile in ("cold-host", "cold-fused")
    _fused = profile == "cold-fused"
    if base == _profile:
        return
    if base == "cold":
        import inspect

        from jax._src import xla_bridge

        callback = getattr(jax, "pure_callback", None)
        batchable = callback is not None and "vmap_method" in inspect.signature(callback).parameters
        # The existing callback kernels broadcast over sweep rows and outer vmap
        # axes. Without this JAX batching API, use the callback-free level loop.
        can_configure_host = batchable and _ASYNC_DISPATCH in jax.config.values
        if xla_bridge.backends_are_initialized():
            warnings.warn(
                "JAX backend already initialized. Cold profile skipped its XLA flags. "
                "Set DIFO_PROFILE=cold before the first JAX device query or computation "
                "to enable them and synchronous CPU dispatch.",
                stacklevel=3,
            )
        elif _cpu_compiler_flags():
            _merge_flags()
            if can_configure_host:
                jax.config.update(_ASYNC_DISPATCH, False)
                _synchronous_cpu_configured = True
        _cold_level_mode = "host" if can_configure_host and _synchronous_cpu_configured else "loop"
    _profile = base


def _configure_device(device: str) -> None:
    """Set JAX's default device. A device query initializes the backend, so a cold profile
    must be selected first (``configure`` applies ``profile`` before ``device``)."""
    global _device, _gpu
    _gpu = None
    if device == "auto":
        if loaded() and _device != "auto":
            jax.config.update("jax_default_device", None)
    elif device in ("cpu", "metal"):
        if loaded():
            jax.config.update("jax_default_device", jax.devices("cpu")[0])
    else:
        from ._autotune import gpu_devices

        devices = gpu_devices(probe=True)
        if devices:
            _gpu = devices[0]
            jax.config.update("jax_default_device", _gpu)
        else:
            warnings.warn(
                "difo: device='gpu' was requested, but JAX has no GPU backend "
                "(install a CUDA build of jax, e.g. pip install 'jax[cuda12]'). Running as device='auto' on "
                "the CPU when available.",
                stacklevel=3,
            )
            if _device != "auto":
                jax.config.update("jax_default_device", None)
            device = "auto"
    _device = device


def _cpu_backend() -> bool:
    if _gpu is not None:
        return False
    if _device in ("cpu", "metal"):
        return True
    if not loaded():
        platforms = os.environ.get("JAX_PLATFORMS") or os.environ.get("JAX_PLATFORM_NAME")
        if platforms:
            return platforms.split(",")[0].strip() == "cpu"
        if not _accelerator_plugins():
            return True
    selected = jax.config.jax_default_device
    return (selected.platform if selected is not None else jax.default_backend()) == "cpu"


def eager_host() -> bool:
    """Whether the profile allows concrete calls to use the CPU host route."""
    return _eager != "jax" and _requested != "jax" and (automatic_device() or _cpu_backend())


def default_profile() -> bool:
    return _requested in ("auto", "default")


def eager_requires_native() -> bool:
    """Whether the default profile requires the native kernel on the host."""
    return default_profile() and _eager != "host"


def device() -> str:
    """The device option in effect, including explicit Metal selection."""
    return _device


def gpu_device():
    """The JAX device selected by ``device="gpu"``, or None."""
    return _gpu


def cold_level_mode(backend: str) -> str | None:
    return _cold_level_mode if _profile == "cold" and backend == "cpu" else None


def host_entries_enabled() -> bool:
    return _host_entries and _profile == "cold"


def fused_enabled() -> bool:
    """Whether transformed CPU calls can use the fused engine."""
    if _device == "metal":
        return True
    if not default_profile():
        return _fused and _cold_level_mode == "host" and _cpu_backend()
    if not _cpu_backend():
        return False
    from . import _native

    return _native.available()


def numpy_build() -> bool:
    return _build == "numpy"


def legacy_model() -> bool:
    return _legacy_model


def static_gathers() -> bool:
    # One gather equation per static-index take; the default profile keeps its programs.
    return _profile == "cold"


def gather_transposes() -> bool:
    # Static takes and segment sums whose transposes are gathers (_static_index): without
    # the CPU fusion emitters every scatter is a serial loop. The default profile keeps its programs.
    return use_cold_components()


def use_cold_components() -> bool:
    return _profile == "cold" and jax.default_backend() == "cpu"
