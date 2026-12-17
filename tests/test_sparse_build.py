import numpy as np
import pytest

import difo
from difo import _native
from difo._native_plan import Plan

pytestmark = pytest.mark.skipif(not _native.available(), reason="needs native kernel")


@pytest.mark.parametrize("factory", [difo.setups.aligo, difo.setups.voyager])
def test_sparse_matches_dense_plans_fields_and_gradients(factory):
    setup, pairs = factory()
    args = setup, [("f", "frequency")], np.geomspace(25, 1000, 7), pairs
    dense, ports, *_ = difo.run_build_step(*args)
    sparse, *_ = difo.run_sparse_build_step(*args)
    a, b = Plan(dense), Plan(sparse)
    for field in ("cpos", "spos", "npos", "cbase", "sbase", "nbase"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    assert len(sparse["signal_matrix"].values) < 4 * a.ns
    x = np.asarray(difo.initial_parameters(dense)).real
    loss = difo.losses.MeanLogSensitivity(np.asarray(ports).ravel(), noise_detector=-1)

    def results(arrays):
        arrays.pop("optimized_parameters")
        return (*difo.simulate(x, **arrays), *difo.value_and_grad(loss, x, arrays))

    for expected, result in zip(results(dense), results(sparse)):
        np.testing.assert_array_equal(expected, result)


def test_sparse_rejects_invalid_grid_and_incompatible_execution():
    setup, pairs = difo.setups.aligo()
    with pytest.raises(ValueError, match="changing_values"):
        difo.run_sparse_build_step(setup, [("f", "frequency")], [], pairs)
    arrays, *_ = difo.run_sparse_build_step(setup, [("f", "frequency")], [100.0], pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    fields = difo.simulate_batch(x[None], arrays)
    for batch, single in zip(fields, difo.simulate(x, **arrays)):
        np.testing.assert_array_equal(batch[0], single)
    old = difo.set_simulate_options(kind="dense")
    try:
        with pytest.raises(RuntimeError, match="native CPU"):
            difo.simulate(x, **arrays)
    finally:
        difo.set_simulate_options(**old)
