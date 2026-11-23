"""differometor-fast: an exact, faster solver backend for the differometor interferometer simulator.

Public API:

* ``import differometor_fast as df`` in place of ``import differometor as df``: ``simulate``,
  ``run_simulation_step``, ``run`` and ``run_setups`` with the fast engine, plus differometor's own
  ``Setup``, ``run_build_step``, ``visualize_setup``, ``power_detector`` and ``signal_detector``.
* ``patch_differometor()`` -- route differometor's own ``simulate`` / ``run`` through the fast engine.
* ``fast_simulate(**simulate_kwargs)`` -- ``simulate`` with engine options (``kind``, refinement).
* ``make_fast_objective(topology_seed, **objective_kwargs)`` -- a genuine ``dfbench.Objective``
  over ``UIFOProblem(size=3)`` with the fast evaluation core.
* ``patch_uifo_problem(problem)`` -- install the fast core on an existing ``UIFOProblem``.
* ``grids`` -- dfbench's broadband grid and the GraviTune bands; ``make_uifo_problem(grid, ...)``.
* ``VERIFIED_CONFIGS`` -- the (size, grid, sensitivity) configurations that passed parity.
* ``enable_startup_caches()`` -- persistent compilation cache and dfbench reference memo
  (bitwise neutral; see docs/performance.md).
* ``configure(profile="cold")`` -- prioritize first evaluation on CPU; ``configure(device="gpu")``,
  ``configure(eager="jax")``, ``configure(build="jax")`` (see ``configure``).
* ``host`` -- the NumPy host engine: ``host.simulate`` and ``host.simulate_with_pullback`` solve a
  built setup without JAX (no tracing, no compilation).

Importing the package does not import JAX: it loads on the first use of a JAX path (``jit``,
``grad``, the dfbench integration, a cold profile). Supported CPU calls use the native
kernel by default. Select ``configure(profile="jax")`` to use the JAX engine. Requires
64-bit JAX; the package enables ``jax_enable_x64``
(differometor does too), through ``JAX_ENABLE_X64`` when JAX is not imported yet.
"""

import importlib as _importlib
import os as _os
import sys as _sys
import types as _types

from . import _lazy, _upstream
from ._profile import configure

if "jax" in _sys.modules:
    _lazy.ready()
else:
    # JAX reads this when it is imported, by this package or by anyone else.
    _os.environ["JAX_ENABLE_X64"] = "true"
    _upstream.ensure()
configure(
    profile=_os.environ.get("DIFFEROMETOR_FAST_PROFILE", "default"),
    eager=_os.environ.get("DIFFEROMETOR_FAST_EAGER"),
    build=_os.environ.get("DIFFEROMETOR_FAST_BUILD"),
    device=_os.environ.get("DIFFEROMETOR_FAST_DEVICE"),
    physics=_os.environ.get("DIFFEROMETOR_FAST_PHYSICS"),
)

# Public name -> defining submodule. Everything is imported on first access.
_EXPORTS = {
    **dict.fromkeys(("cache_dir", "clear_caches", "enable_compilation_cache", "enable_startup_caches"), "_cache"),
    **dict.fromkeys(("CARRIER_REFINE", "CORE_REFINE", "KINDS"), "_engine"),
    **dict.fromkeys(("joint_entries_enabled", "set_joint_entries"), "_joint"),
    **dict.fromkeys(("set_shared_traces", "shared_traces_enabled"), "_shared"),
    **dict.fromkeys(("level_mode", "set_level_mode"), "_sparselu"),
    **dict.fromkeys(("frequency_grid", "grid_ids", "make_uifo_problem"), "grids"),
    "fast_simulate": "simulate",
    **dict.fromkeys(
        (
            "Setup",
            "differometor_patched",
            "initial_parameters",
            "patch_differometor",
            "power_detector",
            "run",
            "run_build_step",
            "run_setups",
            "run_simulation_step",
            "set_simulate_options",
            "signal_detector",
            "simulate",
            "simulate_options",
            "unpatch_differometor",
            "visualize_setup",
        ),
        "dropin",
    ),
    **dict.fromkeys(
        (
            "VERIFIED_CONFIGS",
            "VerifiedConfig",
            "can_share_carrier",
            "can_share_core",
            "jit_objective_vmaps",
            "make_eval_core",
            "make_fast_objective",
            "make_fast_problem",
            "patch_uifo_problem",
            "verified_config",
        ),
        "uifo",
    ),
}
_SUBMODULES = {"grids": "grids", "host": "_host", "physics": "physics", "finesse_reference": "finesse_reference"}


def __getattr__(name):
    if name in _SUBMODULES:
        value = _importlib.import_module(f"{__name__}.{_SUBMODULES[name]}")
    elif name in _EXPORTS:
        value = getattr(_importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_EXPORTS, *_SUBMODULES})


class _Package(_types.ModuleType):
    """``differometor_fast.simulate`` is the drop-in function, as in differometor, although a
    submodule has the same name: importing the submodule must not rebind the attribute."""

    @property
    def simulate(self):
        try:
            return self.__dict__["_simulate"]
        except KeyError:
            from .dropin import simulate

            return self.__dict__.setdefault("_simulate", simulate)

    @simulate.setter
    def simulate(self, value):
        if isinstance(value, _types.ModuleType) and value.__name__ == f"{__name__}.simulate":
            return  # the import system binding the submodule
        self.__dict__["_simulate"] = value

    @simulate.deleter
    def simulate(self):
        self.__dict__.pop("_simulate", None)


_sys.modules[__name__].__class__ = _Package

__version__ = "0.2.0"

__all__ = [
    # differometor's top-level names
    "Setup",
    "power_detector",
    "run",
    "run_build_step",
    "run_setups",
    "run_simulation_step",
    "signal_detector",
    "simulate",
    "visualize_setup",
    # drop-in controls
    "differometor_patched",
    "initial_parameters",
    "patch_differometor",
    "set_simulate_options",
    "simulate_options",
    "unpatch_differometor",
    # engine and dfbench integration
    "CARRIER_REFINE",
    "CORE_REFINE",
    "KINDS",
    "VERIFIED_CONFIGS",
    "VerifiedConfig",
    "cache_dir",
    "can_share_carrier",
    "can_share_core",
    "clear_caches",
    "configure",
    "enable_compilation_cache",
    "enable_startup_caches",
    "fast_simulate",
    "frequency_grid",
    "grid_ids",
    "grids",
    "host",
    "joint_entries_enabled",
    "level_mode",
    "jit_objective_vmaps",
    "make_eval_core",
    "make_fast_objective",
    "make_fast_problem",
    "make_uifo_problem",
    "patch_uifo_problem",
    "set_joint_entries",
    "set_level_mode",
    "set_shared_traces",
    "shared_traces_enabled",
    "verified_config",
]
