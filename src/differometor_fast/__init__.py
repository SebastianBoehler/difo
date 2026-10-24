"""differometor-fast: an exact, faster solver backend for the differometor interferometer simulator.

Public API:

* ``fast_simulate(**simulate_kwargs)`` -- drop-in for ``differometor.simulate.simulate``.
* ``make_fast_objective(topology_seed, **objective_kwargs)`` -- a genuine ``dfbench.Objective``
  over ``UIFOProblem(size=3)`` with the fast evaluation core.
* ``patch_uifo_problem(problem)`` -- install the fast core on an existing ``UIFOProblem``.
* ``grids`` -- dfbench's broadband grid and the GraviTune bands; ``make_uifo_problem(grid, ...)``.
* ``VERIFIED_CONFIGS`` -- the (size, grid, sensitivity) configurations that passed parity.
* ``enable_startup_caches()`` -- persistent compilation cache and dfbench reference memo
  (bitwise neutral; see docs/performance.md).

Requires 64-bit JAX; importing this package enables ``jax_enable_x64`` (differometor does too).
"""

import jax

jax.config.update("jax_enable_x64", True)

from ._engine import CARRIER_REFINE, CORE_REFINE, KINDS  # noqa: E402
from . import grids  # noqa: E402
from ._cache import cache_dir, clear_caches, enable_compilation_cache, enable_startup_caches  # noqa: E402
from ._joint import joint_entries_enabled, set_joint_entries  # noqa: E402
from ._shared import set_shared_traces, shared_traces_enabled  # noqa: E402
from ._sparselu import level_mode, set_level_mode  # noqa: E402
from .grids import frequency_grid, grid_ids, make_uifo_problem  # noqa: E402
from .simulate import fast_simulate  # noqa: E402
from .uifo import (  # noqa: E402
    VERIFIED_CONFIGS, VerifiedConfig, can_share_carrier, can_share_core, verified_config, jit_objective_vmaps, make_eval_core, make_fast_objective, make_fast_problem, patch_uifo_problem)

__version__ = "0.1.0"

__all__ = [
    "CARRIER_REFINE",
    "CORE_REFINE",
    "KINDS",
    "VERIFIED_CONFIGS",
    "VerifiedConfig",
    "cache_dir",
    "can_share_carrier",
    "can_share_core",
    "clear_caches",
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
