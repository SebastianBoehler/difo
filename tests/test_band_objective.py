"""``band=`` on make_fast_problem / make_fast_objective: the default path is the plain
dfbench ``UIFOProblem``, and a band Objective agrees with an Objective over plain
differometor on the same grid (random points, where differometor itself is accurate)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import rel

import differometor_fast as dff

pytestmark = pytest.mark.slow

SEED = 1491006541
KW = dict(max_time=None, verbose=0)


def test_default_path_is_plain_uifo_problem():
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    prob = dff.make_fast_problem(SEED)
    assert type(prob) is UIFOProblem
    assert dff.grids.identify_grid(prob._frequencies) == dff.grids.DEFAULT_GRID
    assert dff.verified_config(prob) == dff.VERIFIED_CONFIGS[0]


def test_band_argument_resolution():
    assert dff.uifo.resolve_grid() == "dfbench:broadband"
    assert dff.uifo.resolve_grid("post_merger") == "gravitune:post_merger"
    assert dff.uifo.resolve_grid(frequency_grid="gravitune:4_8") == "gravitune:4_8"
    with pytest.raises(ValueError):
        dff.uifo.resolve_grid("post_merger", "gravitune:4_8")
    with pytest.raises(KeyError):
        dff.uifo.resolve_grid("nope")


@pytest.mark.parametrize("band,kind", [("post_merger", "root"), ("cosmology", "dense")])
def test_band_objective_matches_differometor(band, kind):
    from dfbench import Objective

    obj = dff.make_fast_objective(SEED, band=band, kind=kind, **KW)
    ref = Objective(dff.make_uifo_problem(f"gravitune:{band}", size=3, topology_seed=SEED), **KW)
    assert type(obj._problem).__name__ == "GridUIFOProblem" and obj._problem.frequency_grid == f"gravitune:{band}"
    z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (3, ref.n_params)))
    obj.start_logging()
    ref.start_logging()
    lf, gf = jax.device_get(obj.vmap_value_and_grad(z))
    lr, gr = jax.device_get(ref.vmap_value_and_grad(z))
    for i in range(z.shape[0]):
        assert abs(lf[i] - lr[i]) / abs(lr[i]) <= 1e-10, (band, i, lf[i], lr[i])
        assert rel(gf[i], gr[i]) <= 1e-7, (band, i, rel(gf[i], gr[i]))


def test_dense_only_band_needs_dense():
    with pytest.raises(NotImplementedError, match="kind 'root'"):
        dff.make_fast_problem(SEED, band="4_8")
