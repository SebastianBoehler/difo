"""The public default selects the native engine only for supported CPU calls."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import difo
from difo import _fused, _native, _profile, dropin, setups


def _build():
    setup, pairs = setups.aligo("space_modulation")
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], np.array([[30.0, 90.0, 300.0]]), pairs)
    x = difo.initial_parameters(arrays).real
    arrays.pop("optimized_parameters")
    return arrays, x


@pytest.mark.skipif(not _native.available(), reason="optional native kernel is not built")
def test_default_native_preserves_jax_transforms():
    arrays, x = _build()

    def loss(p):
        return jnp.log(difo.simulate(p, **arrays)[2]).sum()

    xs = jnp.stack((x, x * 1.000001))
    tangent = jnp.cos(jnp.arange(x.size))
    assert dropin._host_route(x, arrays)
    assert "pure_callback" in str(jax.make_jaxpr(loss)(x))
    batch = jax.jit(jax.vmap(jax.value_and_grad(loss)))(xs)
    forward = jax.jvp(jax.jit(loss), (x,), (tangent,))
    hvp = jax.jit(lambda p: jax.jvp(jax.grad(loss), (p,), (tangent,)))(x)

    def reference(p):
        return jnp.log(difo.fast_simulate(optimized_parameters=p, **arrays)[2]).sum()

    expected = (
        jax.jit(jax.vmap(jax.value_and_grad(reference)))(xs),
        jax.jvp(jax.jit(reference), (x,), (tangent,)),
        jax.jit(lambda p: jax.jvp(jax.grad(reference), (p,), (tangent,)))(x),
    )
    for actual, want in zip(jax.tree.leaves((batch, forward, hvp)), jax.tree.leaves(expected)):
        assert float(jnp.linalg.norm(actual - want) / jnp.linalg.norm(want)) < 1e-8


@pytest.mark.parametrize("reason", ("missing", "unsupported", "gpu", "jax"))
def test_public_default_falls_back_to_jax(reason, monkeypatch):
    if reason == "missing":
        monkeypatch.setattr(_native, "_library", lambda: None)
    elif reason == "unsupported":
        monkeypatch.setattr(_native, "available", lambda: True)
        monkeypatch.setattr(_fused, "applicable", lambda *args, **kwargs: False)
    elif reason == "gpu":
        monkeypatch.setattr(_profile, "_requested", "default")
        monkeypatch.setattr(_profile, "jax", SimpleNamespace(config=jax.config, default_backend=lambda: "gpu"))
    else:
        monkeypatch.setattr(_profile, "_requested", _profile._requested)
        difo.configure(profile="jax")
    arrays, x = _build()
    assert not dropin._host_route(x, arrays)
    simulate = lambda p: difo.simulate(p, **arrays)
    assert "pure_callback" not in str(jax.make_jaxpr(simulate)(x))
