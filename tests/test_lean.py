"""Lean-core changes (docs/profile-2026-10-24.md): the static share proofs decide like the
numerical guard; carrier sharing and the in-place ("scatter") level form, now the defaults,
agree with the previous default to round-off (carrier sharing: the loss bit for bit)."""

import jax
import numpy as np
import pytest

from conftest import TOL_GRAD, TOL_LOSS, points, problem


def test_same_s_and_carrier_proofs():
    from differometor_fast import _shareproof as P
    prob = problem(1491006541)
    q, a, f = dict(prob._q_arrays), dict(prob._ampl_arrays), dict(prob._freq_arrays)
    assert P.same_s(a, f)
    assert not P.same_s(q, a)  # the q setup has its own (larger) signal system
    assert P.same_carrier(q, a) and P.same_carrier(a, f) and P.same_carrier(q, f)


def test_proofs_reject_a_difference_that_reaches_s():
    from differometor_fast import _engine as E
    from differometor_fast import _shareproof as P
    from differometor_fast._entries import make_entry_plan
    prob = problem(1491006541)
    a, f = dict(prob._ampl_arrays), dict(prob._freq_arrays)
    # change the function of a signal entry that feeds S: the proof must fail
    sm = np.asarray(a["signal_matrix"])
    ep = make_entry_plan(a["signal_function_input_indices"], a["signal_function_indices"], a["signal_output_indices"],
                         a["signal_matrix_indices"], sm.shape, E._changing(a))
    plan = E.signal_positions(a, ep, sm, np.asarray(a["carrier_matrix"]).shape[0])[-1]
    u = int(plan.direct[0][np.argmax(plan.direct[0] >= plan.u_static.size)]) - plan.u_static.size
    k = int(np.asarray(a["signal_output_indices"])[0][plan.a_sel[u]])
    fidx = np.array(f["signal_function_indices"])
    fidx[k] = (fidx[k] + 1) % 20
    assert not P.same_s(a, dict(f, signal_function_indices=fidx))
    # change a constant that a carrier entry reads: the carrier proof must fail
    i = int(np.asarray(a["carrier_function_input_indices"])[0, 0])
    p = np.array(f["parameters"])
    p[0, i] += 1.0
    assert not P.same_carrier(a, dict(f, parameters=p))


@pytest.mark.slow
def test_share_proof_matches_guard():
    from differometor_fast import _shareproof as P
    for seed in (42, 2140138500):
        prob = problem(seed)
        assert P.same_s(dict(prob._ampl_arrays), dict(prob._freq_arrays)) == P._share_check(prob, 3, 12345)


def test_level_mode_settings():
    from differometor_fast import _sparselu as SL
    with pytest.raises(ValueError):
        SL.set_level_mode("bogus")
    before = SL.level_mode("cpu")
    with SL.level_mode_as("scatter"):
        assert SL.level_mode() == "scatter"
    assert SL.level_mode("cpu") == before


def test_scatter_factor_and_solve_match_concat():
    import jax.numpy as jnp
    from differometor_fast import _sparselu as SL
    rng = np.random.default_rng(0)
    n = 40
    a = np.where(rng.random((n, n)) < 0.08, rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)), 0)
    a += np.diag(5 + rng.random(n))
    rows, cols = np.nonzero(a)
    plan = SL.make_lu_plan(n, rows, cols)
    vals = jnp.asarray(a[rows, cols])
    b = jnp.asarray(rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)))
    for trans, op in ((0, a), (1, a.T), (2, a.conj().T)):
        xs = {m: SL.solve(plan, SL.factor(plan, vals, m), b, trans, m) for m in ("concat", "scatter")}
        for m, x in xs.items():
            assert np.linalg.norm(op @ np.asarray(x) - np.asarray(b)) < 1e-12 * np.linalg.norm(np.asarray(b)), m
        assert np.allclose(np.asarray(xs["scatter"]), np.asarray(xs["concat"]), rtol=1e-13, atol=0)


@pytest.mark.slow
def test_lean_options_match_legacy():
    """The defaults (scatter on CPU, one carrier solve) against the pre-2026-10-24 default."""
    import differometor_fast as dff
    from differometor_fast import reference as R
    prob = problem(1428616627)
    pts = points(1428616627, prob)
    xs = np.stack([pts[t] for t in ("rand0", "edge0")])
    legacy = dict(level_mode="concat", share_carrier=False)
    variants = {"legacy": legacy, "default": {}, "sharec": dict(legacy, share_carrier=True),
                "scatter": dict(legacy, level_mode="scatter"), "default_joint": dict(joint_entries=True)}
    out = {}
    for name, kw in variants.items():
        core = dff.make_eval_core(prob, **kw)
        assert core.info["share_carrier"] == kw.get("share_carrier", True)
        assert core.info["level_mode"] == kw.get("level_mode", "scatter")
        f = jax.jit(jax.vmap(jax.value_and_grad(R.objective_x(prob, core), has_aux=True)))
        out[name] = jax.device_get(f(xs))
    (l0, a0), g0 = out["legacy"]
    for name, ((l, a), g) in out.items():
        assert np.all(np.abs(l - l0) <= TOL_LOSS * np.abs(l0)), name
        assert np.all(np.linalg.norm(g - g0, axis=1) <= TOL_GRAD * np.linalg.norm(g0, axis=1)), name
        assert np.array_equal(np.asarray(a["is_feasible"]), np.asarray(a0["is_feasible"])), name
    assert np.array_equal(out["sharec"][0][0], l0)  # one carrier solve: the value is bitwise the legacy one
    for a, b in zip(jax.tree_util.tree_leaves(out["default"]), jax.tree_util.tree_leaves(out["default_joint"])):
        assert np.array_equal(np.asarray(a), np.asarray(b))  # joint evaluation stays bitwise neutral
