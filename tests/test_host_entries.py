"""Direct coverage of the experimental cold CPU entry callback."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from differometor_fast import _numpy_components as N
from differometor_fast._components import COLD_FUNCTIONS, _cos_asin
from differometor_fast._entries import EntryPlan
from differometor_fast._host_entries import host_entries


def _case(group):
    rng = np.random.default_rng(62)
    first = np.array([0.02, 0.8, 0.23, 0.015, 1.0, 1.45, 45.0, 1.0])
    params = np.tile(first, (2, 2, 1)) + 1e-3j * rng.normal(size=(2, 2, 8))
    indices = np.arange(16).reshape(2, 8)
    gather = np.array([3, 0, 0, 4, 8, 8, 10, 12, 15])
    plan = EntryPlan(
        ((group, np.array([0, 1]), True), (group, np.array([1, 0]), False)),
        gather,
        indices,
        np.zeros_like(gather),
        np.zeros_like(gather),
    )
    cotangent = rng.normal(size=(2, gather.size)) + 1j * rng.normal(size=(2, gather.size))

    def jax_entries(p):
        component = jax.vmap(jax.vmap(COLD_FUNCTIONS[group]))
        dependent = component(p.reshape(2, 2, 8)).reshape(2, 8)
        independent = component(p.reshape(2, 2, 8)[:1, ::-1]).reshape(1, 8)
        return jnp.concatenate((dependent, jnp.broadcast_to(independent, (2, 8))), axis=1)[:, gather]

    return plan, jnp.array(params.reshape(2, 16)), cotangent, jax_entries


@pytest.mark.parametrize("group", range(len(COLD_FUNCTIONS)), ids=[fn.__name__ for fn in COLD_FUNCTIONS])
def test_host_entries_and_pullback_match_jax(group):
    plan, parameters, cotangent, reference = _case(group)
    got, got_pullback = jax.vjp(jax.jit(lambda p: host_entries(plan, p)), parameters)
    expected, expected_pullback = jax.vjp(jax.jit(reference), parameters)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)
    gradient = expected_pullback(cotangent)[0]
    np.testing.assert_allclose(
        got_pullback(cotangent)[0],
        gradient,
        rtol=1e-12,
        atol=1e-14 + 1e-13 * np.abs(gradient).max(),
    )


def test_host_projection_transpose_matches_both_sides_of_the_cut():
    sine = np.array([0j, 0.99999 + 0j, 1.4 + 0j, -1.4 + 0j, 1.4 + 0.01j, 1.4 - 0.01j])
    cotangent = np.full_like(sine, 0.8 + 0.3j)
    tape = []
    inputs = N.Column(sine, tape)
    result = N.cos_asin(inputs)
    N.transpose(tape, (result,), (cotangent,))
    expected, pullback = jax.vjp(_cos_asin, jnp.asarray(sine))
    np.testing.assert_allclose(result.value, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(inputs.cotangent, pullback(cotangent)[0], rtol=1e-12, atol=1e-15)


def test_host_entry_pullback_under_nested_vmap():
    plan, parameters, cotangent, reference = _case(2)
    designs = parameters * jnp.array([[1.0, 1.01], [1.02, 1.03]])[:, :, None, None]

    def values_and_gradients(fn):
        def loss(p):
            return jnp.real(jnp.sum(fn(p) * cotangent))

        return jax.jit(jax.vmap(jax.vmap(jax.value_and_grad(loss))))(designs)

    for got, expected in zip(values_and_gradients(lambda p: host_entries(plan, p)), values_and_gradients(reference)):
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)


def test_host_used_inputs_match_jaxpr_analysis():
    from differometor.components import FUNCTIONS

    from differometor_fast._entries import used_inputs
    from differometor_fast._host_entries import host_used_inputs

    for n in (7, 8, 9, 12):
        for group in range(len(FUNCTIONS)):
            assert host_used_inputs(group, n) == used_inputs(group, n), (FUNCTIONS[group].__name__, n)
