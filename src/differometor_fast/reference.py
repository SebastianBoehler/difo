"""Reference evaluation cores used to validate the backend.

* ``differometor_eval_core(problem)``: the unmodified ``UIFOProblem._eval_core`` (plain
  differometor 0.0.5), even when a fast core is installed on ``problem``.
* ``refined_eval_core(problem, steps=3)``: the same pipeline with ``steps`` float64
  iterative-refinement steps on every dense solve -- same model, smaller rounding error.
  This is the accuracy yardstick of the parity tests.  It patches
  ``differometor.simulate.solve`` only while the returned function is being traced.
* ``value_and_grad_x(problem, core)``: jit(value_and_grad) of x -> (loss + penalty, aux),
  in bounded x.
"""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp


def differometor_eval_core(problem):
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    return UIFOProblem._eval_core.__get__(problem)


def refined_eval_core(problem, steps=3):
    import differometor.simulate  # noqa: F401

    sim = sys.modules["differometor.simulate"]
    base = differometor_eval_core(problem)

    def refined_solve(matrix, rhs):
        a, b = matrix.astype(jnp.complex128), rhs.astype(jnp.complex128)
        x = jnp.linalg.solve(a, b)
        for _ in range(steps):
            x = x + jnp.linalg.solve(a, b - a @ x)
        return x

    def eval_core(x):
        original = sim.solve
        sim.solve = refined_solve
        try:
            return base(x)
        finally:
            sim.solve = original

    return eval_core


def objective_x(problem, core):
    """x (bounded) -> (loss + penalty, aux) for an eval core."""

    def f(x):
        powers, loss, penalty, violations = core(x)
        return loss + penalty, problem._build_aux(powers, loss, penalty, violations)

    return f


def value_and_grad_x(problem, core):
    return jax.jit(jax.value_and_grad(objective_x(problem, core), has_aux=True))
