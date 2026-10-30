"""Parity on GraviTune bands for each engine the registry lists there: every registered
(grid, kind) is checked on one topology at a random and a saturated point against the
refined reference (loss <= 1e-12, grad <= 1e-9 relative; identical feasibility).  The full
band evidence (deep designs, the weak topology, the health screen) is in docs/bands.md."""

import jax
import numpy as np
import pytest
from conftest import TOL_GRAD, TOL_LOSS, points, rel

import differometor_fast as dff
from differometor_fast import reference as R

pytestmark = pytest.mark.slow

SEED = 1428616627  # the topology of the saturated-point accuracy finding
CASES = [("gravitune:29_166", "root"), ("gravitune:4_8", "dense")]


@pytest.mark.parametrize("grid,kind", CASES, ids=[f"{g}-{k}" for g, k in CASES])
def test_registered_band_matches_refined_reference(grid, kind):
    prob = dff.make_uifo_problem(grid, size=3, topology_seed=SEED)
    cfg = dff.verified_config(prob)
    assert cfg is not None and kind in cfg.kinds, (grid, kind)
    f = R.value_and_grad_x(prob, dff.make_eval_core(prob, kind))
    r = R.value_and_grad_x(prob, R.refined_eval_core(prob))
    pts = points(SEED, prob, n_rand=1, n_edge=1)
    for tag, x in pts.items():
        (lf, af), gf = jax.device_get(f(x))
        (lr, ar), gr = jax.device_get(r(x))
        assert np.isfinite(lf) and np.all(np.isfinite(gf))
        assert abs(lf - lr) / abs(lr) <= TOL_LOSS and rel(gf, gr) <= TOL_GRAD, (
            tag,
            abs(lf - lr) / abs(lr),
            rel(gf, gr),
        )
        assert bool(af["is_feasible"]) == bool(ar["is_feasible"])


def test_low_band_rejects_root_engine():
    prob = dff.make_uifo_problem("gravitune:4_8", size=3, topology_seed=SEED)
    with pytest.raises(NotImplementedError, match="kind 'root'"):
        dff.make_eval_core(prob)
