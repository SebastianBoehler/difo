"""Integration checks with an actual Apple GPU and native UIFO reference."""

import platform
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0]) < 15,
    reason="requires Apple Silicon and macOS 15 or newer",
)


def test_select_starts_and_differentiate():
    import difo

    difo.configure(profile="cold-fused", device="cpu")
    import jax

    from difo.metal import Screen
    from difo.utils import sigmoid_bounding

    p = difo.make_fast_problem(1491006541)
    screen = Screen(p)
    z = np.random.default_rng(42).normal(0, 2, (32, p.n_params))
    x = jax.vmap(lambda v: sigmoid_bounding(v, p.bounds))(z)
    cpu = jax.jit(jax.vmap(p.objective_function))
    for batch in (3, 32, 1, 3):
        losses, _, _ = screen(x[:batch])
        np.testing.assert_allclose(losses, cpu(x[:batch]), atol=2e-5, rtol=0)
        np.testing.assert_array_equal(losses, screen(x[:batch])[0])
    indices, values = screen.shortlist(x, 8)
    expected = np.asarray(cpu(x))
    np.testing.assert_array_equal(indices, np.argsort(expected)[:8])
    np.testing.assert_allclose(values, expected[indices], atol=1e-12, rtol=0)
    value, grad = jax.jit(jax.value_and_grad(p.objective_function))(x[indices[0]])
    np.testing.assert_allclose(value, values[0], atol=1e-12, rtol=0)
    assert np.isfinite(grad).all()
    with pytest.raises(ValueError, match="bounded"):
        screen(x[:, :-1])
    with pytest.raises(ValueError, match="finite"):
        screen(np.full_like(x, np.nan))
    with pytest.raises(ValueError, match="shortlist"):
        screen.shortlist(x, 33)


@pytest.mark.parametrize("seed", [2140138500, 1491006541], ids=["single-port", "homodyne"])
def test_refined_gpu_adjoint_and_reuse(seed):
    import difo

    difo.configure(profile="cold-fused", device="cpu")
    import jax

    from difo.metal import Precise
    from difo.reference import objective_x
    from difo.utils import sigmoid_bounding

    p = difo.make_fast_problem(seed)
    solver = Precise(p)
    cpu = jax.jit(jax.vmap(jax.value_and_grad(objective_x(p, p._eval_core), has_aux=True)))
    rng = np.random.default_rng(42)
    z = rng.normal(0, 2, (33, p.n_params))
    z[1, ::2] = 20.0
    x = np.asarray(jax.vmap(lambda row: sigmoid_bounding(row, p.bounds))(z))
    # Change inputs at a fixed shape and mix retained and forward-only calls.
    for designs in (x[:2], x[:33], x[:8], x[:12], x[:16], x[:23], x[:25], x[:31], x[:17], x[1:2], x[-1:], x[-2:]):
        (values, aux), grad = solver.value_and_grad_aux(designs)
        dispatches = solver.dispatches
        (target, truth), reference = jax.device_get(cpu(designs))
        np.testing.assert_allclose(values, target, atol=1e-12, rtol=1e-12)
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12), aux, truth)
        error = np.linalg.norm(grad - reference, axis=1)
        assert np.all(error <= 1e-9 * np.linalg.norm(reference, axis=1))
        np.testing.assert_allclose(solver(designs)[0], target, atol=1e-12, rtol=1e-12)
        assert dispatches > solver.dispatches > 0
    with pytest.raises(ValueError, match="finite"):
        solver.value_and_grad(np.full_like(x, np.nan))
    with pytest.raises(ValueError, match="bounded"):
        solver(x[:0])


def test_slow_refinement_and_reuse():
    import difo

    difo.configure(profile="cold-fused", device="cpu")
    import jax

    from difo.metal import Precise
    from difo.reference import objective_x
    from difo.utils import sigmoid_bounding
    from scripts.metal.bench_precise import edge_logits, errors, strict_misses

    seed = 2140138500
    p = difo.make_fast_problem(seed)
    solver = Precise(p)
    cpu = jax.jit(jax.vmap(jax.value_and_grad(objective_x(p, p._eval_core), has_aux=True)))
    z = edge_logits(p.n_params, seed, block=4)
    # Cover slow convergence, a growing mode, an early CPU stall, and a
    # large extrapolation. Keep the original batch to check solver reuse.
    x = np.asarray(sigmoid_bounding(z[96:128], p.bounds))
    cases = [(48, 0.1, 25), (48, 0.5, 25), (49, 0.25, 4), (53, 0.25, 25), (63, 0.1, 3)]
    hard = np.stack(
        [
            z[111] + scale * np.random.default_rng(key).normal(size=(32, p.n_params))[index]
            for key, scale, index in cases
        ]
    )
    difficult = np.asarray(sigmoid_bounding(hard, p.bounds))
    for batch in (x, *np.split(difficult, len(cases)), difficult, x[15:16]):
        err = errors(solver.value_and_grad_aux(batch), jax.device_get(cpu(batch)))
        assert solver.dispatches > 0
        assert not strict_misses(err).size
        assert not err["feasibility_mismatch"].any()


def test_multistart_keeps_coordinates_and_checks_original_gradients(tmp_path):
    import difo

    difo.configure(profile="cold-fused", device="cpu")
    from scripts.metal.endpoints import candidates, parameter_keys, rotations
    from scripts.metal.multistart import dataset, retain, snapshot, verify
    from scripts.metal.trajectory import BATCH, prepare

    seed = 1491006541
    problem = difo.make_fast_problem(seed)
    reference, solver, z, state, bounded, advance = prepare(seed)
    x = np.asarray(bounded(z))
    starts = np.arange(BATCH)
    best = snapshot(0, starts, x, solver.value_and_grad_aux(x))
    best = {k: v.copy() for k, v in best.items()}
    z, _ = advance(z, state, best["gradient"])
    active = starts[::-3]
    x = np.asarray(bounded(z[active]))
    current = snapshot(1, active, x, solver.value_and_grad_aux(x))
    original = best["feasible"].copy()
    retain(best, current)
    np.testing.assert_array_equal(best["feasible"][active], original[active] | current["feasible"])
    assert np.any(best["step"] == 1)
    verify(reference, best)
    with pytest.raises(ArithmeticError, match="Native check failed"):
        verify(reference, dict(best, gradient=best["gradient"][::-1]))

    path = tmp_path / "starts.npz"
    count, feasible = dataset(path, seed, problem, starts, best)
    with np.load(path, allow_pickle=False) as rows:
        assert count == len(rows["x"]) == BATCH
        assert feasible == rows["feasible"].sum()
        assert rows["keys"].tolist() == parameter_keys(problem)
        np.testing.assert_array_equal(rows["gradient"], best["gradient"])
    orbit = rotations(problem._topology_string)
    assert len(orbit) == 4 and "GEFGEAAEG-SSSLSLSSSLHS" in orbit
    with pytest.raises(ValueError, match="rotation orbit"):
        candidates(problem, [{"topology": t} for t in orbit])


@pytest.mark.parametrize("seed,block,row", [(2140138500, 0, 72), (311, 5, 135), (316, 0, 172), (320, 6, 151)])
def test_cancelling_detector_gradients(seed, block, row):
    import difo

    difo.configure(profile="cold-fused", device="cpu")
    import jax

    from difo.metal import Precise
    from difo.reference import objective_x
    from difo.utils import sigmoid_bounding
    from scripts.metal.bench_precise import edge_logits, errors, strict_misses

    p = difo.make_fast_problem(seed)
    objective = objective_x(p, p._eval_core)
    reference = jax.jit(jax.vmap(jax.value_and_grad(objective, has_aux=True)))
    value = jax.jit(jax.vmap(objective))
    solver = Precise(p)
    x = np.asarray(sigmoid_bounding(edge_logits(p.n_params, seed, block), p.bounds))
    # Compilation can change the rounding of the detector products with batch
    # size or differentiation. Compare each mode only to its matching graph.
    start = row // 32 * 32
    batches = [x[start : start + 32], x[row : row + 1], x[row : row + 8]]
    if seed == 2140138500:
        # Keep the native readout shape across chunks, even when only the
        # final one-row chunk is ill-conditioned. Also exercise factor replay.
        batches.extend([x[row - 32 : row + 1], x[start : start + 64]])
        # One short chunk and two full chunks. Check both early and late
        # cancellation, including output order when the tail runs first.
        z = np.random.default_rng(65).normal(0, 2, (64, p.n_params))
        ordinary = np.asarray(sigmoid_bounding(z, p.bounds))
        hard = x[row : row + 1]
        batches.extend([np.vstack((ordinary, hard)), np.vstack((hard, ordinary)), np.vstack((ordinary[:-1], hard))])
    for batch in batches:
        result = solver.value_and_grad_aux(batch)
        assert solver.dispatches > 0
        err = errors(result, jax.device_get(reference(batch)))
        assert not strict_misses(err).size
        assert not err["feasibility_mismatch"].any()
        np.testing.assert_allclose(solver(batch)[0], value(batch)[0], rtol=1e-12, atol=0)
