"""The simulation entry points: ``simulate``, ``run_build_step``, ``run_simulation_step``,
``run`` and ``run_setups``.

``import difo as df`` provides the top-level names of ``import differometor as
df``, with the same signatures: ``Setup``, ``visualize_setup`` and the detector functions,
``run_build_step`` (the builder, computed in NumPy, with the model of
``difo.physics``), and ``simulate``, ``run_simulation_step``, ``run`` and
``run_setups`` on the fast engines. ``patch_differometor()`` routes the differometor package's
own ``simulate``, ``run_simulation_step`` and ``run_build_step`` through this package, for
code that must keep importing differometor.

The fast engine builds its sparse plans from the index arrays, so these must be concrete. A call
whose index arrays are traced (for example ``jax.jit(simulate)(**arrays)``) falls back to the
dense solver (``_dense.simulate``) with a warning; close over the arrays and pass only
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
from importlib.util import find_spec
from time import time

import numpy as np

from . import _compat, _lazy, _profile
from ._lazy import jax
from ._sparse_build import SparseBase

KINDS = ("root", "dense")  # _engine.KINDS
# _engine.CARRIER_REFINE and _engine.CORE_REFINE (the engine itself is imported on first use).
_DEFAULT_OPTIONS = {"kind": "root", "carrier_refine": 3, "core_refine": 2}
_OPTIONS = dict(_DEFAULT_OPTIONS)
_LAZY = {
    "Setup": ("setups", "Setup"),
    "power_detector": ("components", "power_detector"),
    "signal_detector": ("components", "signal_detector"),
    "visualize_setup": ("plot", "visualize_setup"),
    "REFERENCE_SIMULATE": ("_dense", "simulate"),  # the dense solver, one LAPACK solve per system
}


def __getattr__(name):
    # The model modules are imported when first asked for (``_dense`` imports JAX).
    try:
        module, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    value = globals()[name] = getattr(importlib.import_module(f"{__package__}.{module}"), attr)
    return value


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


_BUILD_MODULES = ("build", "components")
_BUILD_LOCK = threading.Lock()


def numpy_builder():
    """The module ``difo.build``."""
    import importlib

    return importlib.import_module(f"{__package__}.build")


@contextlib.contextmanager
def numpy_components():
    """Within the block the builder and the component functions compute with NumPy for
    ``jax.numpy``.  Not reentrant; other threads must not call them meanwhile."""
    numpy_builder()
    modules = [sys.modules[f"{__package__}.{name}"] for name in _BUILD_MODULES]
    with _BUILD_LOCK:
        saved = [module.jnp for module in modules]
        for module in modules:
            module.jnp = np
        try:
            yield
        finally:
            for module, jnp in zip(modules, saved):
                module.jnp = jnp


def _builder_arrays(setup, changing_pairs, changing_values, optimization_pairs, numpy=True, *, sparse=False):
    """``(arrays, metadata, layout)`` of the builder for ``setup``: the ``simulate`` arrays by
    name, the index metadata, and ``(parameter names, port_to_index)``. With ``numpy`` the
    builder and the component functions compute with NumPy, else with eager JAX."""
    builder = numpy_builder()
    if not numpy:
        _lazy.ready()
    with numpy_components() if numpy else contextlib.nullcontext():
        instructions, matrices, metadata = builder.build(setup, sparse=sparse)
        to_prepare, carrier, signal, noise = builder.pairs_to_arrays(*instructions, optimization_pairs, changing_pairs)
        prepared = builder.prepare_arrays(*to_prepare, changing_values, parameters=matrices[0])
    names = simulate.__code__.co_varnames[: simulate.__code__.co_argcount]
    built = (*prepared, *matrices, *carrier, *signal, *noise)
    if len(names) != len(built):
        raise ValueError(f"simulate expects {len(names)} arguments, but build produced {len(built)} arrays.")
    # The arrays are JAX arrays; the transfers compile nothing. Without JAX in the process
    # they stay NumPy.
    arrays, metadata = dict(zip(names, built)), tuple(metadata)
    return arrays, metadata, (instructions[4], metadata[4])


def _check_linked_sweep(arrays, names):
    """Links are evaluated once on the base parameters, before a sweep expands them: a
    swept link source would leave the parameters it feeds at their base value."""
    if not np.size(arrays["linking_function_indices"]) or not np.any(np.asarray(arrays["indices_to_link"])):
        return  # the builder's placeholder when nothing is linked
    sources = set(np.asarray(arrays["linked_indices"]).tolist())
    for kind in ("carrier", "signal"):
        for i in np.asarray(arrays[f"{kind}_changing_parameter_indices"]).tolist():
            if i in sources:
                raise ValueError(
                    f"cannot sweep {names[i]}: other parameters are linked to it, and links are "
                    "evaluated before the sweep; build one setup per value instead"
                )


def _check_sweep(changing_pairs, changing_values):
    if changing_pairs and changing_values is not None:
        shape, pairs = np.shape(changing_values), len(changing_pairs)
        if not (shape[:-1] == (pairs,) or (pairs == 1 and len(shape) == 1)) or 0 in shape:
            raise ValueError(
                f"changing_values has shape {shape}; {pairs} changing pair(s) take shape ({pairs}, points) "
                "with at least one point"
            )


def run_build_step(setup, changing_pairs=None, changing_values=None, optimization_pairs=None, timeit=False):
    """Build ``setup`` into the ``simulate`` arrays: ``(arrays, detector_indices,
    mirror_indices, beamsplitter_indices, isolator_indices, port_to_index)``, or
    ``(seconds, (arrays, metadata))`` with ``timeit``.

    changing_pairs / changing_values: the swept ``(component, property)`` pairs and their
    values, shape ``(pairs, points)`` (or ``(points,)`` for one pair). optimization_pairs: the pairs that
    ``optimized_parameters`` sets (a list of pairs shares one value).

    The builder and the component functions run with NumPy (``configure(build="jax")`` runs
    them with eager JAX, which compiles one program per operation and shape: 64 for the
    public UIFO setup, 0.4 s). Concurrent threads must not call the component functions
    during a build. The result holds JAX arrays (NumPy arrays in a process that has not
    imported JAX). If the NumPy build fails, or ``changing_values`` is traced, the JAX build
    runs instead.

    The arrays hold the model of ``difo.physics``: differometor's, with the lower
    signal sideband at -f and vacuum noise at every open port, as in Finesse 3."""
    start = time()
    _check_sweep(changing_pairs, changing_values)
    result = None
    if _profile.numpy_build() and not _lazy.is_tracer(changing_values):
        values = None if changing_values is None else np.asarray(changing_values)
        try:
            result = _builder_arrays(setup, changing_pairs, values, optimization_pairs)
        except Exception:  # noqa: BLE001  (an invalid setup fails the JAX build below too)
            if not _lazy.loaded() and find_spec("jax") is None:
                raise
    if result is None:
        result = _builder_arrays(setup, changing_pairs, changing_values, optimization_pairs, numpy=False)
    arrays, metadata, layout = result
    _check_linked_sweep(arrays, layout[0])
    if not _profile.legacy_model():
        from . import physics

        try:
            arrays = physics.corrected(setup, arrays, layout)
        except Exception as exc:  # noqa: BLE001
            # A build that the builder completes must not fail here: say what the arrays hold.
            warnings.warn(
                "difo: the Finesse corrections (difo.physics) could not be applied "
                f"to this build ({type(exc).__name__}: {exc}); its arrays hold differometor 0.0.5's model.",
                physics.ModelWarning,
                stacklevel=2,
            )
    arrays, metadata = _lazy.as_arrays((arrays, metadata))
    if timeit:
        if _lazy.loaded():
            jax.block_until_ready(arrays)
        return time() - start, (arrays, metadata)
    return arrays, *metadata


def run_sparse_build_step(setup, changing_pairs=None, changing_values=None, optimization_pairs=None):
    """Build concrete native CPU or Metal inputs with sparse carrier, signal and noise matrices.

    The returned arrays support simulate, simulate_batch, vjp and value_and_grad
    on the native engine. Use run_build_step for JAX tracing or dense matrix access.
    """
    from . import _native, physics

    _check_sweep(changing_pairs, changing_values)

    if _profile.device() != "metal" and (
        not _native.available() or not _profile.eager_host() or _profile.gpu_device() is not None
    ):
        raise RuntimeError("sparse assembly requires the native CPU engine")
    values = None if changing_values is None else np.asarray(changing_values)
    arrays, metadata, layout = _builder_arrays(setup, changing_pairs, values, optimization_pairs, sparse=True)
    _check_linked_sweep(arrays, layout[0])
    if not _profile.legacy_model():
        arrays = physics.corrected(setup, arrays, layout)
    if not _native.supports(arrays):
        raise ValueError("the native engine cannot solve this sweep")
    return arrays, *metadata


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


def _host_route(x, arrays, *, key=None) -> bool:
    """Concrete inputs, default options and a setup the host engine covers."""
    if _lazy.is_tracer(x) or _OPTIONS != _DEFAULT_OPTIONS or not _profile.eager_host():
        return False
    if _lazy.loaded() and isinstance(x, jax.Array) and x.committed:
        if any(device.platform != "cpu" for device in x.devices()):
            return False
    from . import _host

    native_only = _profile.eager_requires_native()
    if _host.applicable(arrays, native_only=native_only, key=key):
        return True
    # A core install can still solve supported setups when the kernel was not built.
    return native_only and find_spec("jax") is None and _host.applicable(arrays)


# run_build_step names the built arrays after these parameters, in this order
# (``simulate.__code__.co_varnames``); they are differometor's.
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
    """Solve a built setup: ``(carrier.T, signal.T, noise)``; ``**arrays`` of ``run_build_step``.

    carrier: the field at every port, shape (ports, carrier points). signal: the upper and
    lower signal sidebands and the mechanical unknowns, shape (2 ports + mechanical, signal
    points). noise: the quantum noise amplitude spectral density at each ``qnoised``/``qhd``
    detector. ``optimized_parameters=None`` means the setup's own values
    (``initial_parameters``)."""
    arrays = dict(locals())
    x = arrays.pop("optimized_parameters")
    if x is None:
        x = initial_parameters(arrays)
    if not _lazy.is_tracer(arrays["optimized_value_indices"]):
        from ._host import check_parameters, parameter_count

        check_parameters(x, parameter_count(np.asarray(arrays["optimized_value_indices"])))
    sparse = isinstance(carrier_matrix, SparseBase)
    if sparse and (_lazy.is_tracer(x) or _traced(arrays)):
        raise ValueError("sparse builds require concrete CPU inputs or concrete Metal inputs")
    if _profile.device() == "metal" and (_traced(arrays) or _OPTIONS != _DEFAULT_OPTIONS):
        raise ValueError("Metal requires static build arrays and default solve options")
    if _traced(arrays):
        warnings.warn(
            "difo.simulate got traced index arrays and used the dense solver; "
            "close over the build arrays and pass only optimized_parameters through jit",
            stacklevel=2,
        )
        from . import _dense

        return _dense.simulate(optimized_parameters=x, **arrays)
    from . import _autotune, _host

    key = _host._key(arrays)
    if _host_route(x, arrays, key=key):
        try:
            plan = _host.front(arrays, key=key)
            result = _host.simulate(x, arrays, plan)
            engine = "native" if plan.context._native is not None else "numpy"
            _autotune.record(None, 1, 1, engine=engine)
            if _profile.automatic_device() and _lazy.loaded():
                with jax.default_device(jax.local_devices(backend="cpu")[0]):
                    return _lazy.as_arrays(result)
            return _lazy.as_arrays(result)
        except Exception as exc:  # noqa: BLE001
            if _profile.device() == "metal" or sparse or (not _lazy.loaded() and find_spec("jax") is None):
                raise
            # The host route only accelerates: a setup it cannot plan, or a system it cannot
            # solve (an exactly singular matrix raises on the host), goes to the JAX engine.
            warnings.warn(
                f"difo: the host route failed ({type(exc).__name__}: {exc}); using the JAX engine",
                stacklevel=2,
            )
    if sparse:
        raise RuntimeError("sparse builds require the native CPU engine with default solve options")
    if isinstance(x, np.ndarray):
        x = jax.numpy.asarray(x)
    if _lazy.is_tracer(x) and _OPTIONS == _DEFAULT_OPTIONS and _profile.fused_enabled():
        from . import _fused

        default = _profile.default_profile()
        if _fused.applicable(arrays, native_only=default):
            return _fused.fused_simulate(x, arrays, differentiable=default)
    if _profile.device() == "metal":
        raise RuntimeError("The supplied inputs cannot be dispatched to Metal")
    from .simulate import fast_simulate

    result = fast_simulate(optimized_parameters=x, **arrays, **_OPTIONS)
    if not _lazy.is_tracer(result[0]):
        from . import _autotune

        device = next((d for d in result[0].devices() if d.platform in ("gpu", "cuda", "rocm")), None)
        _autotune.record(device, 1, 1)
    return result


def run_simulation_step(simulation_arrays: dict, jit_simulation: bool = False, timeit: bool = False):
    """Run ``simulate`` on the arrays of ``run_build_step``; ``(seconds, results)`` with ``timeit``.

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
    """Build ``setup`` and simulate it.

    Returns ``(carrier, signal, noise, detector_indices, mirror_indices, beamsplitter_indices,
    isolator_indices, port_to_index)``."""
    simulation_arrays, *metadata = run_build_step(setup, changing_pairs, changing_values, optimization_pairs)
    carrier, signal, noise = run_simulation_step(simulation_arrays)
    return carrier, signal, noise, *metadata


def run_setups(setups, frequencies):
    """``run(setup, [("f", "frequency")], frequencies)`` for each setup."""
    return [run(setup, [("f", "frequency")], frequencies) for setup in setups]


# ---- the differometor package, when it is installed ---------------------------------------
_ORIGINALS = {}
_PATCHED = ("simulate", "run_simulation_step", "run_build_step")


def _differometor():
    """The differometor package and its module ``differometor.simulate``, originals recorded."""
    import importlib

    try:
        package = importlib.import_module("differometor")
        module = importlib.import_module("differometor.simulate")
    except ImportError as exc:
        raise ImportError(
            "patch_differometor() routes the differometor package through difo and needs "
            "it installed (pip install differometor); code that imports difo needs no patch"
        ) from exc
    if not _ORIGINALS:
        if getattr(module.simulate, "__module__", None) == __name__:
            raise RuntimeError("differometor.simulate was patched before difo recorded the original")
        for name in _PATCHED:
            _ORIGINALS[name] = getattr(module, name)
    return package, module


def _check_signature():
    from importlib.metadata import version

    ours = list(inspect.signature(simulate).parameters)
    theirs = list(inspect.signature(_ORIGINALS["simulate"]).parameters)
    if ours != theirs:
        raise RuntimeError(
            f"differometor {version('differometor')} changed the arguments of simulate; this difo cannot patch it"
        )


class _Restore:
    """Returned by ``patch_differometor``; as a context manager it restores differometor on exit."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        unpatch_differometor()
        return False


def patch_differometor() -> _Restore:
    """Make the differometor package's own ``simulate``, ``run_simulation_step``,
    ``run_build_step``, ``run`` and ``run_setups`` use this package, for code that imports
    differometor and cannot change the import. Needs the differometor package installed.

    Patches ``differometor.simulate``, ``differometor.run_simulation_step`` and
    ``differometor.run_build_step``, and the same names in the module ``differometor.simulate``
    (which ``run`` and ``run_setups`` call). Code that bound these names before patching
    (``from differometor import simulate``) keeps the original. ``unpatch_differometor()``
    restores them; ``with patch_differometor(): ...`` patches for one block."""
    owners = _differometor()
    _check_signature()
    _compat.share()
    ours = {"simulate": simulate, "run_simulation_step": run_simulation_step, "run_build_step": run_build_step}
    for owner in owners:
        for name in _PATCHED:
            setattr(owner, name, ours[name])
    return _Restore()


def unpatch_differometor() -> None:
    for owner in _differometor():
        for name in _PATCHED:
            setattr(owner, name, _ORIGINALS[name])


def differometor_patched() -> bool:
    module = sys.modules.get("differometor.simulate")
    return module is not None and module.simulate is simulate
