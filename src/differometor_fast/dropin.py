"""Drop-in replacements for differometor's simulation entry points.

``import differometor_fast as df`` provides the top-level names of ``import differometor as df``.
``simulate``, ``run_simulation_step``, ``run`` and ``run_setups`` solve with the fast engine;
``Setup``, ``visualize_setup`` and the detector functions are differometor's own, and
``run_build_step`` is differometor's builder, computed in NumPy.
``patch_differometor()`` routes differometor's ``simulate`` and ``run_simulation_step`` through
the fast engine, for code that imports differometor directly.

The fast engine builds its sparse plans from the index arrays, so these must be concrete. A call
whose index arrays are traced (for example ``jax.jit(simulate)(**arrays)``) falls back to
differometor's solver with a warning; close over the arrays and pass only
``optimized_parameters`` through ``jit``/``grad``/``vmap`` instead.

A call whose inputs are all concrete (no ``jit``, ``grad`` or ``vmap`` around it) is solved on
the host in NumPy by ``_host``: nothing is traced or compiled. Importing this module does not
import JAX; it loads when a JAX path is first used, and results are JAX arrays from then on
(NumPy arrays in a process that never imports JAX).
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import threading
import warnings
from importlib.metadata import version
from time import time

import numpy as np

from . import _lazy, _profile, _upstream
from ._lazy import jax

KINDS = ("root", "dense")  # _engine.KINDS
# _engine.CARRIER_REFINE and _engine.CORE_REFINE (the engine itself is imported on first use).
_DEFAULT_OPTIONS = {"kind": "root", "carrier_refine": 3, "core_refine": 2}
_OPTIONS = dict(_DEFAULT_OPTIONS)
_LAZY = {
    "Setup": ("differometor.setups", "Setup"),
    "power_detector": ("differometor.components", "power_detector"),
    "signal_detector": ("differometor.components", "signal_detector"),
    "visualize_setup": ("differometor.plot", "visualize_setup"),
    "REFERENCE_SIMULATE": ("differometor.simulate", "simulate"),
    "REFERENCE_RUN_SIMULATION_STEP": ("differometor.simulate", "run_simulation_step"),
    "reference_run_build_step": ("differometor.simulate", "run_build_step"),
}


def __getattr__(name):
    # differometor's own names; its JAX modules (and Plotly) are imported when first asked for.
    try:
        module, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    if name.startswith("REFERENCE_"):
        _reference()
        return _ORIGINALS[name]
    import importlib

    value = globals()[name] = getattr(importlib.import_module(module), attr)
    return value


_ORIGINALS = {}


def _reference():
    """The module ``differometor.simulate``, with its original functions recorded."""
    import importlib

    module = importlib.import_module("differometor.simulate")
    if not _ORIGINALS:
        if getattr(module.simulate, "__module__", None) == __name__:
            raise RuntimeError("differometor.simulate was patched before differometor_fast recorded the original")
        _ORIGINALS["REFERENCE_SIMULATE"] = module.simulate
        _ORIGINALS["REFERENCE_RUN_SIMULATION_STEP"] = module.run_simulation_step
    return module


def set_simulate_options(kind=None, carrier_refine=None, core_refine=None) -> dict:
    """Engine options of the drop-in ``simulate`` (see ``fast_simulate``); None keeps a value.
    Returns the previous options.

    With options other than the defaults, calls use the JAX engine."""
    old = dict(_OPTIONS)
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    for name, value in (("kind", kind), ("carrier_refine", carrier_refine), ("core_refine", core_refine)):
        if value is not None:
            _OPTIONS[name] = value
    return old


def simulate_options() -> dict:
    return dict(_OPTIONS)


_BUILD_MODULES = ("differometor.build", "differometor.components")
_BUILD_LOCK = threading.Lock()


def numpy_builder():
    """The module ``differometor.build``."""
    import importlib

    return importlib.import_module("differometor.build")


@contextlib.contextmanager
def numpy_components():
    """Within the block differometor's builder and component functions compute with NumPy for
    ``jax.numpy``.  Not reentrant; other threads must not call them meanwhile."""
    numpy_builder()
    modules = [sys.modules[name] for name in _BUILD_MODULES]
    with _BUILD_LOCK:
        saved = [module.jnp for module in modules]
        for module in modules:
            module.jnp = np
        try:
            yield
        finally:
            for module, jnp in zip(modules, saved):
                module.jnp = jnp


def _numpy_build(setup, changing_pairs, changing_values, optimization_pairs, timeit):
    """The body of ``differometor.simulate.run_build_step`` on differometor's builder, with
    NumPy for ``jax.numpy`` in the builder and the component functions."""
    start = time()
    builder = numpy_builder()
    with numpy_components():
        instructions, matrices, metadata = builder.build(setup)
        to_prepare, carrier, signal, noise = builder.pairs_to_arrays(*instructions, optimization_pairs, changing_pairs)
        prepared = builder.prepare_arrays(*to_prepare, changing_values, parameters=matrices[0])
    names = simulate.__code__.co_varnames[: simulate.__code__.co_argcount]
    built = (*prepared, *matrices, *carrier, *signal, *noise)
    if len(names) != len(built):
        raise ValueError(f"simulate expects {len(names)} arguments, but build produced {len(built)} arrays.")
    # differometor returns JAX arrays; the transfers compile nothing. Without JAX in the
    # process the arrays stay NumPy.
    arrays, metadata = _lazy.as_arrays((dict(zip(names, built)), tuple(metadata)))
    if timeit:
        return time() - start, (arrays, metadata)
    return arrays, *metadata


def _upstream_build(setup, changing_pairs, changing_values, optimization_pairs, timeit):
    if _profile.numpy_build() and not _lazy.is_tracer(changing_values):
        values = None if changing_values is None else np.asarray(changing_values)
        try:
            return _numpy_build(setup, changing_pairs, values, optimization_pairs, timeit)
        except Exception:  # noqa: BLE001  (an invalid setup fails the JAX build below too)
            pass
    return _reference().run_build_step(setup, changing_pairs, changing_values, optimization_pairs, timeit)


def run_build_step(
    setup, changing_pairs=None, changing_values=None, optimization_pairs=None, timeit=False, *, physics=None
):
    """``differometor.simulate.run_build_step``: build ``setup`` into the ``simulate`` arrays.

    By default differometor's builder and component functions run with NumPy for
    ``jax.numpy`` (``configure(build="jax")`` restores the eager JAX build). The build is
    concrete work, and eager JAX compiles one program per operation and shape (64 for the
    public UIFO setup, 0.4 s). Concurrent threads must not call differometor's component
    functions during this build. The result holds JAX arrays as usual (NumPy arrays in a
    process that has not imported JAX). NumPy and XLA may round elementary functions
    differently: the public UIFO fixture builds bit for bit, voyager differs by one ulp in a
    few matrix entries that ``simulate`` recomputes (identical outputs). If the NumPy build
    fails, or ``changing_values`` is traced, differometor's JAX build runs instead.

    physics: ``"upstream"`` builds differometor's model, ``"finesse"`` the model that agrees
    with Finesse 3 (the lower sideband at -f, vacuum at every open port; see
    ``differometor_fast.physics``). ``None`` takes ``configure(physics=...)``, default
    ``"upstream"``. The arrays have the same names either way and run on every engine."""
    physics = _profile.physics() if physics is None else physics
    if physics not in ("upstream", "finesse"):
        raise ValueError(f"physics must be 'upstream' or 'finesse', got {physics!r}")
    result = _upstream_build(setup, changing_pairs, changing_values, optimization_pairs, timeit)
    if physics == "upstream":
        return result
    if _lazy.is_tracer(changing_values):
        raise ValueError("physics='finesse' needs concrete changing_values: build outside jit")
    from .physics import finesse_arrays

    if timeit:
        seconds, (arrays, metadata) = result
        start = time()
        arrays = finesse_arrays(setup, arrays)
        return seconds + time() - start, (arrays, metadata)
    arrays, *metadata = result
    return finesse_arrays(setup, arrays), *metadata


def initial_parameters(simulation_arrays: dict):
    """The optimized-parameter vector that leaves the built setup unchanged.

    ``run_build_step`` returns ``optimized_parameters=None`` when optimization pairs are given;
    this reads each optimized value from the setup's own parameters."""
    values = np.asarray(simulation_arrays["optimized_value_indices"])
    params = np.asarray(simulation_arrays["parameters"])[
        0, np.asarray(simulation_arrays["optimized_parameter_indices"])
    ]
    x = np.zeros(values.max() + 1, dtype=params.dtype)
    x[values] = params
    return _lazy.as_arrays(x)


def _traced(arrays: dict) -> bool:
    return _lazy.any_tracer(arrays)


def _host_route(x, arrays) -> bool:
    """Concrete inputs, default options and a setup the host engine covers."""
    if _lazy.is_tracer(x) or _OPTIONS != _DEFAULT_OPTIONS or not _profile.eager_host():
        return False
    if _lazy.loaded() and isinstance(x, jax.Array) and x.committed:
        if any(device.platform != "cpu" for device in x.devices()):
            return False
    from . import _host

    return _host.applicable(arrays, native_only=_profile.eager_requires_native())


# The parameter names and order must equal differometor.simulate.simulate's: run_build_step
# names the built arrays after them (``simulate.__code__.co_varnames``).
def simulate(
    optimized_parameters,
    optimized_parameter_indices,
    optimized_value_indices,
    carrier_changing_parameter_indices,
    carrier_changing_values,
    signal_changing_parameter_indices,
    signal_changing_values,
    parameters,
    carrier_matrix,
    signal_matrix,
    noise_matrix,
    noise_selection_vectors,
    qhd_parameter_indices,
    qhd_placing_indices,
    linked_indices,
    linking_function_indices,
    indices_to_link,
    carrier_function_input_indices,
    carrier_function_indices,
    carrier_output_indices,
    carrier_matrix_indices,
    signal_function_input_indices,
    signal_function_indices,
    signal_output_indices,
    signal_matrix_indices,
    signal_carrier_indices,
    signal_carrier_placing_indices,
    noise_function_input_indices,
    noise_function_indices,
    noise_output_indices,
    noise_system_matrix_indices,
):
    """``differometor.simulate.simulate`` solved by the fast engine: ``(carrier.T, signal.T, noise)``.

    ``optimized_parameters=None`` means the setup's own values (``initial_parameters``)."""
    arrays = dict(locals())
    x = arrays.pop("optimized_parameters")
    if x is None:
        x = initial_parameters(arrays)
    if _traced(arrays):
        warnings.warn(
            "differometor_fast.simulate got traced index arrays and used differometor's solver; "
            "close over the build arrays and pass only optimized_parameters through jit",
            stacklevel=2,
        )
        _reference()
        return _ORIGINALS["REFERENCE_SIMULATE"](optimized_parameters=x, **arrays)
    if _host_route(x, arrays):
        from . import _host

        try:
            return _lazy.as_arrays(_host.simulate(x, arrays))
        except Exception as exc:  # noqa: BLE001
            # The host route only accelerates: a setup it cannot plan, or a system it cannot
            # solve (an exactly singular matrix raises on the host), goes to the JAX engine.
            warnings.warn(
                f"differometor_fast: the host route failed ({type(exc).__name__}: {exc}); using the JAX engine",
                stacklevel=2,
            )
    if isinstance(x, np.ndarray):
        x = jax.numpy.asarray(x)
    if _lazy.is_tracer(x) and _OPTIONS == _DEFAULT_OPTIONS and _profile.fused_enabled():
        from . import _fused

        default = _profile.default_profile()
        if _fused.applicable(arrays, native_only=default):
            return _fused.fused_simulate(x, arrays, differentiable=default)
    from .simulate import fast_simulate

    return fast_simulate(optimized_parameters=x, **arrays, **_OPTIONS)


def run_simulation_step(simulation_arrays: dict, jit_simulation: bool = False, timeit: bool = False):
    """``differometor.simulate.run_simulation_step`` with the fast engine.

    With ``jit_simulation`` the build arrays are closed over and only ``optimized_parameters``
    is a jit argument, so the fast engine applies."""
    arrays = dict(simulation_arrays)
    x = arrays.pop("optimized_parameters")
    if x is None:
        x = initial_parameters(arrays)
    function = jax.jit(lambda x: simulate(x, **arrays)) if jit_simulation else (lambda x: simulate(x, **arrays))
    if jit_simulation:
        function(x)  # warmup compilation
    start = time()
    results = function(x)
    if timeit:
        if _lazy.loaded():
            jax.block_until_ready(results)
        return time() - start, results
    return results


def run(setup, changing_pairs=None, changing_values=None, optimization_pairs=None):
    """``differometor.run``: build ``setup`` and simulate it with the fast engine.

    Returns ``(carrier, signal, noise, detector_indices, mirror_indices, beamsplitter_indices,
    isolator_indices)``."""
    simulation_arrays, *metadata = run_build_step(setup, changing_pairs, changing_values, optimization_pairs)
    carrier, signal, noise = run_simulation_step(simulation_arrays)
    return carrier, signal, noise, *metadata


def run_setups(setups, frequencies):
    """``differometor.simulate.run_setups``: ``run(setup, [("f", "frequency")], frequencies)`` per setup."""
    return [run(setup, [("f", "frequency")], frequencies) for setup in setups]


def _check_signature():
    _reference()
    ours = list(inspect.signature(simulate).parameters)
    theirs = list(inspect.signature(_ORIGINALS["REFERENCE_SIMULATE"]).parameters)
    if ours != theirs:
        raise RuntimeError(
            f"differometor {version('differometor')} changed the arguments of simulate; "
            "this differometor_fast cannot patch it"
        )


class _Restore:
    """Returned by ``patch_differometor``; as a context manager it restores differometor on exit."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        unpatch_differometor()
        return False


def patch_differometor() -> _Restore:
    """Make differometor's own ``simulate``, ``run_simulation_step``, ``run`` and ``run_setups``
    use the fast engine.

    Patches ``differometor.simulate``, ``differometor.run_simulation_step`` and the same names
    in the module ``differometor.simulate`` (which ``run`` and ``run_setups`` call). Code that
    bound these names before patching (``from differometor import simulate``) keeps the
    original. ``unpatch_differometor()`` restores them; ``with patch_differometor(): ...``
    patches for one block."""
    _check_signature()
    for owner in (_upstream.package(), _reference()):
        owner.simulate = simulate
        owner.run_simulation_step = run_simulation_step
    return _Restore()


def unpatch_differometor() -> None:
    reference = _reference()
    for owner in (_upstream.package(), reference):
        owner.simulate = _ORIGINALS["REFERENCE_SIMULATE"]
        owner.run_simulation_step = _ORIGINALS["REFERENCE_RUN_SIMULATION_STEP"]


def differometor_patched() -> bool:
    module = sys.modules.get("differometor.simulate")
    return module is not None and module.simulate is simulate
