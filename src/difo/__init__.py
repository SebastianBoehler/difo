"""difo: a fast, differentiable frequency-domain interferometer simulator.

Public API (the names and signatures of differometor, so ``import difo as df``
replaces ``import differometor as df``):

* ``Setup``, ``setups`` (``voyager``, ``aligo``, ``uifo``), ``components``, ``build``, ``utils``,
  ``visualize_setup``, ``power_detector``, ``signal_detector`` -- describing an interferometer.
* ``run_build_step`` -- build a setup into arrays; ``simulate``, ``run_simulation_step``, ``run``,
  ``run_setups`` -- solve them (carrier fields, signal sidebands, quantum noise). ``simulate``
  composes with ``jax.jit``, ``jax.grad`` and ``jax.vmap``.
* ``spatial`` -- scalar Hermite–Gaussian mode fields and centered mode-mismatch coupling.
* ``physics`` -- the model: Finesse 3's (docs/accuracy.md).
* ``host`` -- the NumPy host engine: ``host.simulate`` and ``host.simulate_with_pullback`` solve a
  built setup without JAX (no tracing, no compilation).
* ``fast_simulate(**simulate_kwargs)`` -- ``simulate`` with engine options (``kind``, refinement).
* ``configure(profile=..., device=..., eager=..., build=...)`` -- process-wide options (see
  ``configure``); ``enable_startup_caches()`` -- persistent compilation cache.
* dfbench integration (optional): ``make_uifo_problem(grid, ...)``, ``make_fast_objective``,
  ``patch_uifo_problem``, ``grids``, ``VERIFIED_CONFIGS``.
* ``patch_differometor()`` -- route an installed differometor package through this one.

Importing the package does not import JAX: it loads on the first use of a JAX path (``jit``,
``grad``, the dfbench integration, a cold profile). Supported CPU calls use the native
kernel by default. Select ``configure(profile="jax")`` to use the JAX engine. Requires
64-bit JAX; the package enables ``jax_enable_x64``, through ``JAX_ENABLE_X64`` when JAX is
not imported yet.
"""

import importlib as _importlib
import os as _os
import sys as _sys
import types as _types

from . import _compat, _lazy
from ._profile import configure

_compat.install()

if "jax" in _sys.modules:
    _lazy.ready()
else:
    # JAX reads this when it is imported, by this package or by anyone else.
    _os.environ["JAX_ENABLE_X64"] = "true"
# An empty variable is unset.
configure(
    profile=_os.environ.get("DIFO_PROFILE") or "auto",
    eager=_os.environ.get("DIFO_EAGER") or None,
    build=_os.environ.get("DIFO_BUILD") or None,
    device=_os.environ.get("DIFO_DEVICE") or None,
)

# Public name -> defining submodule. Everything is imported on first access.
_EXPORTS = {
    "info": "_autotune",
    **dict.fromkeys(("cache_dir", "clear_caches", "enable_compilation_cache", "enable_startup_caches"), "_cache"),
    **dict.fromkeys(("CARRIER_REFINE", "CORE_REFINE", "KINDS"), "_engine"),
    **dict.fromkeys(("joint_entries_enabled", "set_joint_entries"), "_joint"),
    **dict.fromkeys(("set_shared_traces", "shared_traces_enabled"), "_shared"),
    **dict.fromkeys(("level_mode", "set_level_mode"), "_sparselu"),
    **dict.fromkeys(("frequency_grid", "grid_ids", "make_uifo_problem"), "grids"),
    "fast_simulate": "simulate",
    **dict.fromkeys(("simulate_batch", "value_and_grad", "vjp"), "optimization"),
    **dict.fromkeys(
        (
            "Setup",
            "differometor_patched",
            "initial_parameters",
            "patch_differometor",
            "power_detector",
            "run",
            "run_build_step",
            "run_sparse_build_step",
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
_SUBMODULES = {
    **{
        name: name
        for name in (
            "build",
            "components",
            "fock",
            "fock_density",
            "fock_squeezing",
            "gaussian",
            "grids",
            "losses",
            "rf",
            "noise",
            "katscript",
            "open_system",
            "physics",
            "plot",
            "setups",
            "spatial",
            "spatial_cavity",
            "spatial_maps",
            "spatial_network",
            "spatial_trace",
            "uifo",
            "utils",
        )
    },
    "finesse_reference": "finesse_reference",
    "host": "_host",
}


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
    """``difo.simulate`` is the function, as in differometor, although a submodule
    has the same name: importing the submodule must not rebind the attribute."""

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

__version__ = "0.4.0.dev0"

__all__ = [
    # the simulator
    "Setup",
    "build",
    "components",
    "finesse_reference",
    "fock",
    "fock_density",
    "fock_squeezing",
    "gaussian",
    "losses",
    "rf",
    "noise",
    "katscript",
    "open_system",
    "physics",
    "spatial",
    "spatial_cavity",
    "spatial_maps",
    "spatial_network",
    "spatial_trace",
    "plot",
    "setups",
    "utils",
    "power_detector",
    "run",
    "run_build_step",
    "run_sparse_build_step",
    "run_setups",
    "run_simulation_step",
    "signal_detector",
    "simulate",
    "simulate_batch",
    "value_and_grad",
    "vjp",
    "visualize_setup",
    # controls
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
    "info",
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
