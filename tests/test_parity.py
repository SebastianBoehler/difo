"""Parity of the default engine vs the refined reference (differometor + 3 float64
refinement steps on every dense solve) on several topologies, random and saturated points.

Tolerances: loss <= 1e-12 relative, gradient <= 1e-9 relative (norm-wise), identical
feasibility and violations.  1428616627 contains the saturated point (edge0) at which plain
differometor loses ~1e-3 of the loss; the fast engine must still match the refined reference.
"""

import jax
import numpy as np
import pytest
from conftest import TOL_GRAD, TOL_LOSS, points, problem, rel

import differometor_fast as dff
from differometor_fast import reference as R

pytestmark = pytest.mark.slow

SEEDS = [1491006541, 42, 2026, 1428616627]  # 2026 is non-homodyne; 1428616627 has the hard saturated point


@pytest.fixture(scope="module", params=SEEDS, ids=str)
def evaluated(request):
    seed = request.param
    prob = problem(seed)
    fns = {
        "fast": R.value_and_grad_x(prob, dff.make_eval_core(prob)),
        "refin": R.value_and_grad_x(prob, R.refined_eval_core(prob)),
        "ref": R.value_and_grad_x(prob, R.differometor_eval_core(prob)),
    }
    out = {}
    for tag, x in points(seed, prob).items():
        out[tag] = {k: jax.device_get(f(x)) for k, f in fns.items()}
    return seed, out


def test_loss_and_grad_match_refined_reference(evaluated):
    seed, out = evaluated
    for tag, o in out.items():
        (lf, af), gf = o["fast"]
        (lr, ar), gr = o["refin"]
        assert np.isfinite(lf) and np.all(np.isfinite(gf))
        assert abs(lf - lr) / abs(lr) <= TOL_LOSS, (seed, tag, abs(lf - lr) / abs(lr))
        assert rel(gf, gr) <= TOL_GRAD, (seed, tag, rel(gf, gr))


def test_feasibility_identical(evaluated):
    seed, out = evaluated
    for tag, o in out.items():
        af, ar, a0 = o["fast"][0][1], o["refin"][0][1], o["ref"][0][1]
        assert bool(af["is_feasible"]) == bool(ar["is_feasible"]) == bool(a0["is_feasible"]), (seed, tag)
        np.testing.assert_allclose(np.asarray(af["violations"]), np.asarray(ar["violations"]), rtol=1e-9, atol=1e-12)


def test_differometor_error_dominates_at_saturated_point(evaluated):
    """The accuracy finding: where differometor and the refined reference disagree, the fast
    engine sides with the refined reference."""
    seed, out = evaluated
    if seed != 1428616627:
        pytest.skip("finding is documented on 1428616627 edge0")
    (l0, _), _ = out["edge0"]["ref"]
    (lr, _), _ = out["edge0"]["refin"]
    (lf, _), _ = out["edge0"]["fast"]
    err_ref, err_fast = abs(l0 - lr) / abs(lr), abs(lf - lr) / abs(lr)
    print(f"differometor vs refined: {err_ref:.2e}; fast vs refined: {err_fast:.2e}")
    assert err_ref > 1e3 * max(err_fast, 1e-16)


def test_dense_fallback_matches(evaluated):
    seed, out = evaluated
    if seed != SEEDS[0]:
        pytest.skip("one topology is enough for the fallback")
    prob = problem(seed)
    f = R.value_and_grad_x(prob, dff.make_eval_core(prob, kind="dense"))
    pts = points(seed, prob)  # same RNG sequence as the fixture, so tags name the same points
    for tag in ("rand0", "edge0"):
        x = pts[tag]
        (ld, ad), gd = jax.device_get(f(x))
        (lr, ar), gr = out[tag]["refin"]
        assert abs(ld - lr) / abs(lr) <= TOL_LOSS and rel(gd, gr) <= TOL_GRAD, (
            tag,
            abs(ld - lr) / abs(lr),
            rel(gd, gr),
        )
        assert bool(ad["is_feasible"]) == bool(ar["is_feasible"])


def test_batched_vmap_matches_per_point(evaluated):
    """The optimizer path: vmap over points equals the per-point evaluation."""
    seed, out = evaluated
    if seed != SEEDS[0]:
        pytest.skip("one topology is enough")
    prob = problem(seed)
    core = dff.make_eval_core(prob)
    f = jax.jit(jax.vmap(jax.value_and_grad(R.objective_x(prob, core), has_aux=True)))
    pts = points(seed, prob)
    (lb, ab), gb = jax.device_get(f(np.stack(list(pts.values()))))
    for i, tag in enumerate(pts):
        (lr, _), gr = out[tag]["refin"]
        assert abs(lb[i] - lr) / abs(lr) <= TOL_LOSS and rel(gb[i], gr) <= TOL_GRAD, tag


R3_TESTED = ["r3-root32", "r3-root96", "r3-inv"]  # experimental round-3 engines (opt-in, engine=...)


@pytest.mark.parametrize("engine", R3_TESTED)
def test_round3_engines_match_refined_reference(evaluated, engine):
    seed, out = evaluated
    if seed not in (SEEDS[0], 1428616627):
        pytest.skip("round-3 engines: one random and the saturated-finding topology")
    prob = problem(seed)
    core = dff.make_eval_core(prob, engine=engine)
    f = jax.jit(jax.vmap(jax.value_and_grad(R.objective_x(prob, core), has_aux=True)))
    pts = points(seed, prob)
    (lb, ab), gb = jax.device_get(f(np.stack(list(pts.values()))))
    for i, tag in enumerate(pts):
        (lr, ar), gr = out[tag]["refin"]
        assert abs(lb[i] - lr) / abs(lr) <= TOL_LOSS and rel(gb[i], gr) <= TOL_GRAD, (engine, tag)
        assert bool(ab["is_feasible"][i]) == bool(ar["is_feasible"])
