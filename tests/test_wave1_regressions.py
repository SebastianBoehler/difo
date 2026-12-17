"""Wave 1 correctness regression tests."""

from __future__ import annotations

import numpy as np
import pytest

import difo
from difo import _fused, _host, _native, losses, setups


def test_shared_optimization_pairs_update_all_members_in_either_order():
    for order in (
        [("itmx", "reflectivity"), ("itmy", "reflectivity")],
        [("itmy", "reflectivity"), ("itmx", "reflectivity")],
    ):
        setup_a, _ = setups.aligo()
        # Replace individual itmx/itmy reflectivities with a shared group while keeping other params.
        base_setup, base_pairs = setups.aligo()
        shared_pairs = [p for p in base_pairs if p not in {("itmx", "reflectivity"), ("itmy", "reflectivity")}]
        shared_pairs.append(order)
        arr_shared, *_ = difo.run_build_step(base_setup, [("f", "frequency")], [[100.0]], shared_pairs)
        arr_tuple, *_ = difo.run_build_step(
            base_setup, [("f", "frequency")], [[100.0]], [*shared_pairs[:-1], tuple(order)]
        )

        # Also build a plain unshared setup where both reflectivities move together via parameter map.
        arr_indep, *_ = difo.run_build_step(setup_a, [("f", "frequency")], [[100.0]], base_pairs)
        x_indep = np.array(difo.initial_parameters(arr_indep).real)
        arr_indep.pop("optimized_parameters")
        idx_x = base_pairs.index(("itmx", "reflectivity"))
        idx_y = base_pairs.index(("itmy", "reflectivity"))
        x_shared = np.array(difo.initial_parameters(arr_shared).real)
        x_shared[-1] = 0.98
        x_indep[idx_x] = 0.98
        x_indep[idx_y] = 0.98
        arr_shared.pop("optimized_parameters")
        arr_tuple.pop("optimized_parameters")

        out_shared = difo.simulate(x_shared, **arr_shared)
        out_tuple = difo.simulate(x_shared, **arr_tuple)
        out_indep = difo.simulate(x_indep, **arr_indep)
        for a, b, c in zip(out_shared, out_tuple, out_indep):
            np.testing.assert_allclose(a, c, rtol=1e-13, atol=1e-15)
            np.testing.assert_allclose(b, c, rtol=1e-13, atol=1e-15)

        _, g_shared = difo.value_and_grad(losses.mean_log_noise, x_shared, arr_shared)
        _, g_indep = difo.value_and_grad(losses.mean_log_noise, x_indep, arr_indep)
        np.testing.assert_allclose(g_shared[-1], g_indep[idx_x] + g_indep[idx_y], rtol=1e-11, atol=1e-12)


def test_duplicate_optimization_target_rejected():
    setup, pairs = setups.aligo()
    with pytest.raises(ValueError, match="Duplicate optimization target"):
        difo.run_build_step(setup, [("f", "frequency")], [[100.0]], [*pairs, ("itmx", "reflectivity")])
    with pytest.raises(ValueError, match="Duplicate optimization target"):
        difo.run_build_step(setup, [("f", "frequency")], [[100.0]], [*pairs[:-1], [pairs[-1], pairs[-1]]])


def test_unlinked_build_after_linked_preserves_parameter_zero(monkeypatch):
    from difo import build

    # Reproduce a registry whose first link changes its input, regardless of test order.
    links = [lambda x: x * 2]
    monkeypatch.setattr(build, "LINKING_FUNCTIONS", links)
    s_unlinked = difo.Setup()
    s_unlinked.add("laser", "l0", power=2.0)
    s_unlinked.add("mirror", "m1", reflectivity=0.9, tuning=0.0)
    s_unlinked.space("l0", "m1", length=1.0)
    s_unlinked.add("detector", "d", target="m1", port="left", direction="out")
    s_unlinked.add("frequency", "f", frequency=100.0)
    arr1, *_ = difo.run_build_step(s_unlinked, [("f", "frequency")], [[100.0]], [("l0", "power")])
    i = int(arr1["linking_function_indices"][0])
    assert i == 1 and links[i](3.5) == 3.5
    difo.run_build_step(s_unlinked, [("f", "frequency")], [[100.0]], [("l0", "power")])
    assert len(links) == 2

    arr1.pop("optimized_parameters")
    carrier = difo.simulate(np.array([3.5]), **arr1)[0]
    assert np.max(difo.power_detector(carrier)) == pytest.approx(3.5)


def test_numpy_fused_context_returns_isolated_copies():
    setup, pairs = setups.aligo()
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], [[100.0]], pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    row = _host.front(arrays).row(x)[0]
    orig = _fused._native_supported
    _fused._native_supported = lambda _a: False
    try:
        ctx = _fused.Context(arrays)
        c1, _s1, n1 = ctx.forward(row)
        c1_ref, n1_ref = c1.copy(), n1.copy()
        c1[...] = 999.0
        n1[...] = 999.0
        c2, _s2, n2 = ctx.forward(row)
        np.testing.assert_array_equal(c2, c1_ref)
        np.testing.assert_array_equal(n2, n1_ref)
    finally:
        _fused._native_supported = orig


def test_signal_invalid_target_rejected():
    s = difo.Setup()
    s.add("laser", "l0", power=1.0)
    s.add("mirror", "m1", reflectivity=0.9)
    s.space("l0", "m1", length=1.0)
    s.add("free_mass", "m1sus", mass=40.0, target="m1")
    s.add("frequency", "f", frequency=100.0)
    s.add("signal", "sig", target="m1", amplitude=1.0, phase=0.0)
    with pytest.raises(ValueError, match="unsupported target"):
        difo.run_build_step(s, [("f", "frequency")], [[100.0]], [("m1", "tuning")])


@pytest.mark.skipif(not _native.available(), reason="concrete batch requires native CPU")
def test_complex_sweep_values_match_across_host_batch_and_jax():
    setup, pairs = setups.aligo()
    sweep = np.array([[100.0 + 3.0j, 250.0 - 5.0j]])
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], sweep, pairs)
    x = difo.initial_parameters(arrays).real
    arrays.pop("optimized_parameters")

    out_sim = difo.simulate(x, **arrays)
    out_batch = difo.simulate_batch(np.stack([x, x * (1.0 + 1e-6)]), arrays)
    v_sim, pb = difo.vjp(x, arrays)
    loss_val, g_val = difo.value_and_grad(losses.mean_log_noise, x, arrays)
    lv, cts = losses.mean_log_noise(*v_sim)
    np.testing.assert_allclose(loss_val, lv, rtol=1e-13)
    np.testing.assert_allclose(g_val, pb(cts), rtol=1e-9, atol=1e-12)
    for a, b in zip(out_sim, out_batch):
        np.testing.assert_allclose(a, b[0], rtol=1e-13, atol=1e-14)

    jax = pytest.importorskip("jax")
    old = difo._profile.profile()
    difo.configure(profile="jax")
    try:
        out_jax = difo.simulate(jax.numpy.asarray(x), **arrays)
    finally:
        difo.configure(profile=old)
    for a, b in zip(out_sim, out_jax):
        np.testing.assert_allclose(a, np.asarray(b), rtol=1e-11, atol=1e-12)


@pytest.mark.slow
def test_shared_factor_keeps_full_signal_refinement():
    jax = pytest.importorskip("jax")
    from difo import _engine

    cases = []
    for mode in ("amplitude_modulation", "frequency_modulation"):
        setup, pairs = setups.aligo(mode)
        arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], [19.0, 100.0, 3500.0], pairs)
        x = jax.numpy.asarray(difo.initial_parameters(arrays).real)
        arrays.pop("optimized_parameters")
        cases.append((arrays, x))

    @jax.jit
    def solve():
        states = [_engine.setup_state(a, x) for a, x in cases]
        shared = _engine.solve_signals_shared(states, _engine.factor(states[0]))
        separate = [_engine.solve_signal_and_noise(st, _engine.factor(st))[0] for st in states]
        return shared, separate

    shared, separate = solve()
    for got, reference in zip(shared, separate, strict=True):
        np.testing.assert_allclose(got, reference, rtol=1e-14, atol=0, equal_nan=False)
