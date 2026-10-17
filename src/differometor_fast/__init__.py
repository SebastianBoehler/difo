"""differometor-fast: an exact, faster solver backend for the differometor interferometer simulator.

Public API:

* ``fast_simulate(**simulate_kwargs)`` -- drop-in for ``differometor.simulate.simulate``.
* ``make_fast_objective(topology_seed, **objective_kwargs)`` -- a genuine ``dfbench.Objective``
  over ``UIFOProblem(size=3)`` with the fast evaluation core.
* ``patch_uifo_problem(problem)`` -- install the fast core on an existing ``UIFOProblem``.

Requires 64-bit JAX; importing this package enables ``jax_enable_x64`` (differometor does too).
"""

import jax

jax.config.update("jax_enable_x64", True)

from ._engine import CARRIER_REFINE, CORE_REFINE, KINDS  # noqa: E402
from .simulate import fast_simulate  # noqa: E402
from .uifo import (  # noqa: E402
    can_share_core, jit_objective_vmaps, make_eval_core, make_fast_objective, make_fast_problem, patch_uifo_problem)

__version__ = "0.1.0"

__all__ = [
    "CARRIER_REFINE",
    "CORE_REFINE",
    "KINDS",
    "can_share_core",
    "fast_simulate",
    "jit_objective_vmaps",
    "make_eval_core",
    "make_fast_objective",
    "make_fast_problem",
    "patch_uifo_problem",
]
