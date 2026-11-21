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
* ``configure(profile="cold")`` -- prioritize first evaluation on CPU.

Requires 64-bit JAX; importing this package enables ``jax_enable_x64`` (differometor does too).
"""

import os as _os

import jax

from ._profile import configure

jax.config.update("jax_enable_x64", True)
configure(profile=_os.environ.get("DIFFEROMETOR_FAST_PROFILE", "default"))

from . import grids  # noqa: E402
from ._cache import cache_dir, clear_caches, enable_compilation_cache, enable_startup_caches  # noqa: E402
from ._engine import CARRIER_REFINE, CORE_REFINE, KINDS  # noqa: E402
from ._joint import joint_entries_enabled, set_joint_entries  # noqa: E402
from ._shared import set_shared_traces, shared_traces_enabled  # noqa: E402
from ._sparselu import level_mode, set_level_mode  # noqa: E402
from .grids import frequency_grid, grid_ids, make_uifo_problem  # noqa: E402
from .simulate import fast_simulate  # noqa: E402

# isort: split
# Bound after the submodule import, so ``differometor_fast.simulate`` is the function, as in differometor.
from .dropin import (  # noqa: E402
    Setup,
    differometor_patched,
    initial_parameters,
    patch_differometor,
    power_detector,
    run,
    run_build_step,
    run_setups,
    run_simulation_step,
    set_simulate_options,
    signal_detector,
    simulate,
    simulate_options,
    unpatch_differometor,
    visualize_setup,
)
from .uifo import (  # noqa: E402
    VERIFIED_CONFIGS,
    VerifiedConfig,
    can_share_carrier,
    can_share_core,
    jit_objective_vmaps,
    make_eval_core,
    make_fast_objective,
    make_fast_problem,
    patch_uifo_problem,
    verified_config,
)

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
