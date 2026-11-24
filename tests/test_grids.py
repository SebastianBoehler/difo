"""Frequency grids, the GridUIFOProblem and the verified-configuration registry."""

import warnings

import numpy as np
import pytest
from conftest import HAS_JAX, problem

import difo
from difo import grids


@pytest.mark.skipif(not HAS_JAX, reason="grid identification also checks the dfbench JAX grid")
def test_gravitune_grids_are_float32_logspace():
    ids = grids.grid_ids()
    assert ids[0] == grids.DEFAULT_GRID and len(ids) == 27
    for gid in ids[1:]:
        g = grids.frequency_grid(gid)
        ls = np.logspace(np.log10(g[0]), np.log10(g[-1]), 50).astype(np.float32).astype(np.float64)
        assert g.shape == (50,) and np.array_equal(g, ls), gid
        assert grids.identify_grid(g) == gid
    assert "commit" in grids.gravitune_provenance()["source"]


@pytest.mark.slow  # builds UIFO problems
def test_default_grid_is_dfbench_grid():
    prob = problem(42)
    assert grids.identify_grid(prob._frequencies) == grids.DEFAULT_GRID
    assert difo.verified_config(prob) == difo.VERIFIED_CONFIGS[0]
    # GraviTune's broadband grid is float32: a different grid id
    assert grids.identify_grid(grids.frequency_grid("gravitune:broadband")) == "gravitune:broadband"


def test_unknown_grid_raises():
    with pytest.raises(KeyError):
        grids.frequency_grid("gravitune:nope")
    with pytest.raises(KeyError):
        grids.frequency_grid("custom")


@pytest.fixture(scope="module")
def low_band_problem():
    pytest.importorskip("dfbench")
    from difo import _testing

    with _testing.legacy_model():  # compared with dfbench's own UIFOProblem below
        return grids.make_uifo_problem("gravitune:4_8", size=3, topology_seed=42)


@pytest.mark.slow  # builds UIFO problems
def test_grid_problem_matches_uifo_problem_except_grid(low_band_problem):
    p, p0 = low_band_problem, problem(42)
    assert type(p).__name__ == "GridUIFOProblem" and p.frequency_grid == "gravitune:4_8"
    assert np.array_equal(np.asarray(p._frequencies), grids.frequency_grid("gravitune:4_8"))
    assert p.topology_string == p0.topology_string and np.array_equal(p.bounds, p0.bounds)
    assert np.all(np.isfinite(np.asarray(p._target_sensitivities)))
    for k, v in p0._q_arrays.items():  # only frequency-dependent build arrays may differ
        if "signal_changing" not in k:
            assert np.array_equal(np.asarray(v), np.asarray(p._q_arrays[k])), k


@pytest.mark.slow  # builds UIFO problems
def test_grid_problem_spec_roundtrip(low_band_problem):
    from dfbench.core.problem import build_problem_from_spec

    q = build_problem_from_spec(low_band_problem.to_spec())
    assert type(q).__name__ == "GridUIFOProblem" and q.frequency_grid == "gravitune:4_8"
    assert q.topology_string == low_band_problem.topology_string


@pytest.mark.slow  # builds UIFO problems
def test_registry_guard_messages():
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    p40 = UIFOProblem(size=3, topology_seed=42, n_frequencies=40)
    with pytest.raises(NotImplementedError, match=r"n_frequencies != 50 \(pass allow_unverified"):
        difo.make_eval_core(p40)
    custom = grids.make_uifo_problem("gravitune:4_8", size=3, topology_seed=42)
    custom._frequencies = custom._frequencies * 1.5  # a grid nobody verified
    with pytest.raises(NotImplementedError, match="frequency grid a custom grid"):
        difo.make_eval_core(custom)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        difo.make_eval_core(custom, allow_unverified=True)
    assert any("custom grid" in str(x.message) for x in w)


@pytest.mark.skipif(not HAS_JAX, reason="needs JAX for the UIFO integration")
def test_every_registered_grid_is_known():
    for cfg in difo.VERIFIED_CONFIGS:
        assert cfg.grid in grids.grid_ids() and cfg.size == 3
        assert cfg.sensitivity == "sensitivity_qamplfreq_noise"
        assert cfg.kinds and set(cfg.kinds) <= set(difo.uifo.ALL_KINDS)


@pytest.mark.slow  # builds UIFO problems
@pytest.mark.skipif(not HAS_JAX, reason="needs JAX for the UIFO integration")
def test_dense_only_entry_guards_root_and_resolves_auto(monkeypatch):
    from difo import uifo

    entry = uifo.VerifiedConfig(3, "gravitune:4_8", "sensitivity_qamplfreq_noise", ("dense",), "test")
    monkeypatch.setattr(uifo, "VERIFIED_CONFIGS", uifo.VERIFIED_CONFIGS + (entry,))
    p = grids.make_uifo_problem("gravitune:4_8", size=3, topology_seed=42)
    with pytest.raises(
        NotImplementedError, match=r"kind 'root' on frequency grid gravitune:4_8 \(verified there: dense\)"
    ):
        difo.make_eval_core(p)
    with pytest.raises(NotImplementedError, match="kind 'r3'"):
        difo.make_eval_core(p, engine="r3-root96")
    difo.make_eval_core(p, "dense")  # verified: no warning, no error
    difo.patch_uifo_problem(p, "auto")
    assert p._fast_info["kind"] == "dense" and "auto_resolved" in p._fast_info
