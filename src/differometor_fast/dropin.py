"""Drop-in replacements for differometor's simulation entry points.

``import differometor_fast as df`` provides the top-level names of ``import differometor as df``.
``simulate``, ``run_simulation_step``, ``run`` and ``run_setups`` solve with the fast engine;
``Setup``, ``visualize_setup`` and the detector functions are differometor's own, and
``run_build_step`` is differometor's builder (computed in NumPy under the cold profile).
``patch_differometor()`` routes differometor's ``simulate`` and ``run_simulation_step`` through
the fast engine, for code that imports differometor directly.

The fast engine builds its sparse plans from the index arrays, so these must be concrete. A call
whose index arrays are traced (for example ``jax.jit(simulate)(**arrays)``) falls back to
differometor's solver with a warning; close over the arrays and pass only
``optimized_parameters`` through ``jit``/``grad``/``vmap`` instead.
"""

from __future__ import annotations

import inspect
import sys
import threading
import warnings
from importlib.metadata import version
from time import time

import differometor
import jax
import numpy as np
from differometor import Setup, power_detector, signal_detector, visualize_setup  # noqa: F401
from differometor.simulate import run_build_step as reference_run_build_step

from . import _engine as E
from . import _profile
from .simulate import fast_simulate

_REFERENCE = sys.modules["differometor.simulate"]
REFERENCE_SIMULATE = _REFERENCE.simulate
REFERENCE_RUN_SIMULATION_STEP = _REFERENCE.run_simulation_step
_OPTIONS = {"kind": "root", "carrier_refine": E.CARRIER_REFINE, "core_refine": E.CORE_REFINE}


def set_simulate_options(kind=None, carrier_refine=None, core_refine=None) -> dict:
    """Engine options of the drop-in ``simulate`` (see ``fast_simulate``); None keeps a value.
    Returns the previous options."""
    old = dict(_OPTIONS)
    if kind is not None and kind not in E.KINDS:
        raise ValueError(f"kind must be one of {E.KINDS}, got {kind!r}")
    for name, value in (("kind", kind), ("carrier_refine", carrier_refine), ("core_refine", core_refine)):
        if value is not None:
            _OPTIONS[name] = value
    return old


def simulate_options() -> dict:
    return dict(_OPTIONS)


_BUILD_MODULES = ("differometor.build", "differometor.components")
_BUILD_LOCK = threading.Lock()


def _numpy_build(setup, changing_pairs, changing_values, optimization_pairs, timeit):
    modules = [sys.modules[name] for name in _BUILD_MODULES]
    with _BUILD_LOCK:
        saved = [module.jnp for module in modules]
        for module in modules:
            module.jnp = np
        try:
            result = reference_run_build_step(setup, changing_pairs, changing_values, optimization_pairs, timeit)
        finally:
            for module, jnp in zip(modules, saved):
                module.jnp = jnp
    # differometor returns JAX arrays; the transfers compile nothing.
    return jax.tree.map(lambda v: jax.numpy.asarray(v) if isinstance(v, np.ndarray) else v, result)


def run_build_step(setup, changing_pairs=None, changing_values=None, optimization_pairs=None, timeit=False):
    """``differometor.simulate.run_build_step``: build ``setup`` into the ``simulate`` arrays.

    The cold profile runs differometor's builder and component functions with NumPy for
    ``jax.numpy``. The build is concrete work, and eager JAX compiles one program per
    operation and shape (64 for the public UIFO setup). Concurrent threads must not call
    differometor's component functions during this build. The result holds JAX arrays as
    usual. NumPy and XLA may round elementary functions differently: the public UIFO
    fixture builds bit for bit, voyager differs by one ulp in a few matrix entries that
    ``simulate`` recomputes (identical outputs). If the NumPy build fails, or
    ``changing_values`` is traced, differometor's JAX build runs instead."""
    if _profile.numpy_build() and not isinstance(changing_values, jax.core.Tracer):
        values = None if changing_values is None else np.asarray(changing_values)
        try:
            return _numpy_build(setup, changing_pairs, values, optimization_pairs, timeit)
        except Exception:  # noqa: BLE001  (an invalid setup fails the JAX build below too)
            pass
    return reference_run_build_step(setup, changing_pairs, changing_values, optimization_pairs, timeit)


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
    return jax.numpy.asarray(x)


def _traced(arrays: dict) -> bool:
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(arrays))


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
        return REFERENCE_SIMULATE(optimized_parameters=x, **arrays)
    if _profile.fused_enabled():
        from . import _fused

        if _fused.applicable(arrays):
            return _fused.fused_simulate(x, arrays)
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
    ours = list(inspect.signature(simulate).parameters)
    theirs = list(inspect.signature(REFERENCE_SIMULATE).parameters)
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
    for owner in (differometor, _REFERENCE):
        owner.simulate = simulate
        owner.run_simulation_step = run_simulation_step
    return _Restore()


def unpatch_differometor() -> None:
    for owner in (differometor, _REFERENCE):
        owner.simulate = REFERENCE_SIMULATE
        owner.run_simulation_step = REFERENCE_RUN_SIMULATION_STEP


def differometor_patched() -> bool:
    return _REFERENCE.simulate is simulate
