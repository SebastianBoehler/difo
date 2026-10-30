"""Objective swap: an original dfbench Objective and one from ``make_fast_objective``, driven
by the same call sequence, must log the same things (counters, eval types, feasibility,
params, penalties, powers) and agree on losses / gradients within differometor's own error."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import differometor_fast as dff

pytestmark = pytest.mark.slow
SEED = 1491006541
SAVE = [
    "is_feasible",
    "batched_loss",
    "batched_is_feasible",
    "penalty",
    "violations",
    "power_values",
    "batched_penalty",
    "grad",
    "eval_type",
]


def drive(obj, n, rng_seed=3):
    rng = np.random.default_rng(rng_seed)
    obj.set_space_mode(True, unit_mapping=jax.nn.sigmoid, inverse_unit_mapping=lambda u: jnp.log(u) - jnp.log1p(-u))
    obj.warmup_vmap_value_and_grad_aux(batch_size=2)
    obj.warmup_value_and_grad()
    obj.start_logging()

    def z(*s):
        return jnp.asarray(rng.normal(0, 2, (*s, n)))

    obj.vmap_value_and_grad_aux(z(2))
    obj.value(z())
    obj.value_and_grad(z())
    obj.vmap_value(z(2))
    obj(z())


def _rel_rows(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim == 0:
        return float(abs(a - b) / max(abs(b), 1e-300))
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    return float(np.max(np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-300)))


@pytest.fixture(scope="module")
def objectives():
    from dfbench import Objective
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    kw = dict(max_time=None, verbose=0, save_batched_params_history=True, save=SAVE)
    o_ref = Objective(UIFOProblem(size=3, topology_seed=SEED), **kw)
    o_fast = dff.make_fast_objective(SEED, **kw)
    drive(o_ref, o_ref.n_params)
    drive(o_fast, o_fast.n_params)
    return o_ref, o_fast


def test_same_surface(objectives):
    o_ref, o_fast = objectives
    assert type(o_ref) is type(o_fast) and type(o_ref._problem) is type(o_fast._problem)
    assert o_ref.problem_spec == o_fast.problem_spec
    assert o_ref.optimization_pairs == o_fast.optimization_pairs
    assert np.array_equal(o_ref.bounds, o_fast.bounds)
    assert "_eval_core" in vars(o_fast._problem) and "_eval_core" not in vars(o_ref._problem)
    assert o_fast._problem._fast_info["kind"] == "root"


def test_same_counters(objectives):
    o_ref, o_fast = objectives
    for attr in (
        "eval_count",
        "log_call_count",
        "eval_type_counts",
        "improvement_count",
        "best_eval_index",
        "best_batch_index",
        "best_is_feasible",
    ):
        assert getattr(o_ref, attr) == getattr(o_fast, attr), attr


def test_same_histories(objectives):
    o_ref, o_fast = objectives
    for attr, tol in (
        ("is_feasible_history", 0.0),
        ("params_history", 0.0),
        ("loss_history", 1e-8),
        ("penalty_history", 1e-8),
        ("violations_history", 1e-8),
        ("grad_history", 1e-6),
        ("power_hard_history", 1e-8),
        ("power_soft_history", 1e-8),
        ("power_detector_history", 1e-6),
    ):
        hr, hf = getattr(o_ref, attr), getattr(o_fast, attr)
        assert len(hr) == len(hf), attr
        for r, f in zip(hr, hf):
            assert (r is None) == (f is None), attr
            if r is None:
                continue
            if np.asarray(r).dtype == bool or tol == 0.0:
                assert np.array_equal(np.asarray(r), np.asarray(f)), attr
            else:
                assert _rel_rows(f, r) <= tol, (attr, _rel_rows(f, r))


def test_set_penalty_fn_keeps_fast_core():
    from dfbench.problems.base_problem import relu_penalty

    obj = dff.make_fast_objective(SEED, verbose=0)
    core = obj._problem._eval_core
    obj.set_penalty_fn(relu_penalty)
    assert obj._problem._eval_core is core and obj._problem._power_penalty_fn is relu_penalty


def test_jit_vmaps_objective_logs_the_same(objectives):
    """jit_objective_vmaps changes only how dfbench's batched methods are dispatched."""
    _, o_fast = objectives
    kw = dict(max_time=None, verbose=0, save_batched_params_history=True, save=SAVE)
    o_jit = dff.make_fast_objective(SEED, jit_vmaps=True, **kw)
    drive(o_jit, o_jit.n_params)
    assert type(o_jit) is type(o_fast) and o_jit._fast_jit_vmaps
    for attr in ("eval_count", "log_call_count", "eval_type_counts", "improvement_count", "best_eval_index"):
        assert getattr(o_jit, attr) == getattr(o_fast, attr), attr
    for attr in ("is_feasible_history", "params_history", "loss_history", "grad_history", "penalty_history"):
        for a, b in zip(getattr(o_jit, attr), getattr(o_fast, attr)):
            if a is not None:
                np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-12, atol=0)
    assert not hasattr(o_fast._vmap_value_and_grad_aux_func, "lower")  # dfbench default: vmap(jit(f))
    o_jit._bind_evaluation_functions()  # the path set_space_mode / set_penalty_fn take
    assert hasattr(o_jit._vmap_value_and_grad_aux_func, "lower")  # still jit(vmap(f))
