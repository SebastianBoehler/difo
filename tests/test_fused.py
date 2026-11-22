"""The ``cold-fused`` profile: simulate and its VJP as two NumPy host callbacks."""

import pytest
from test_cold_profile import _fresh

_CASES = [
    ("voyager", "space_modulation"),
    ("voyager", "amplitude_modulation"),
    ("voyager", "frequency_modulation"),
    ("aligo", "space_modulation"),
    ("aligo", "amplitude_modulation"),
]


@pytest.mark.parametrize("name,mode", _CASES)
def test_fused_matches_default(name, mode):
    # Outputs, and gradients of the noise and of the carrier powers, against the default
    # engine. Gradients through near-zero signal amplitudes (Voyager's frequency modulation
    # readout) differ from the default engine by up to 1e-3 in cold-host as well: both cold
    # profiles use the static-pivot sparse LU there.
    _fresh(
        f"""
        import jax, jax.numpy as jnp, numpy as np
        from differometor import setups
        import differometor_fast as dff
        from differometor_fast import _profile

        assert _profile.fused_enabled()
        setup, pairs = getattr(setups, {name!r})({mode!r})
        freqs = jnp.logspace(1, 3.7, 23)[None]
        arrays, *_ = dff.run_build_step(setup, [('f', 'frequency')], freqs, pairs)
        x = dff.initial_parameters(arrays).real
        del arrays['optimized_parameters']

        def noise_loss(p):
            return jnp.mean(jnp.log(dff.simulate(p, **arrays)[2]))

        def carrier_loss(p):
            return jnp.sum(jnp.log1p(dff.power_detector(dff.simulate(p, **arrays)[0])))

        def run():
            return (jax.jit(lambda p: dff.simulate(p, **arrays))(x),
                    jax.jit(jax.grad(noise_loss))(x), jax.jit(jax.grad(carrier_loss))(x))

        jaxpr = jax.make_jaxpr(jax.grad(noise_loss))(x)
        assert len(jaxpr.jaxpr.eqns) < 150, len(jaxpr.jaxpr.eqns)  # cold-host: ~900
        outs, gn, gc = run()
        dff.configure(profile='default')
        assert not _profile.fused_enabled()
        routs, rgn, rgc = run()
        rel = lambda a, b: float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))
        for got, want in zip(outs, routs):
            assert got.shape == want.shape and got.dtype == want.dtype
            assert rel(got, want) < 1e-9, rel(got, want)
        for got, want in ((gn, rgn), (gc, rgc)):
            assert got.dtype == want.dtype and rel(got, want) < 1e-8, rel(got, want)
        """,
        profile="cold-fused",
        timeout=300,
    )


def test_fused_vmap_and_carrier_sweep_fallback():
    _fresh(
        """
        import jax, jax.numpy as jnp, numpy as np
        from differometor import setups
        import differometor_fast as dff

        setup, pairs = setups.voyager('space_modulation')
        arrays, *_ = dff.run_build_step(setup, [('f', 'frequency')], jnp.array([[30., 300.]]), pairs)
        x = dff.initial_parameters(arrays).real
        del arrays['optimized_parameters']
        xs = jnp.stack([x, x * (1 + 1e-6)])
        loss = lambda p: jnp.sum(jnp.log(dff.simulate(p, **arrays)[2]))
        batched = jax.vmap(jax.grad(loss))(xs)
        single = jax.grad(loss)(xs[1])
        np.testing.assert_allclose(batched[1], single, rtol=1e-12)

        # A carrier (tuning) sweep has several carrier rows: the engine solves it.
        arrays, *_ = dff.run_build_step(setup, [('bs', 'tuning')], jnp.linspace(0., 1., 3)[None], pairs)
        x = dff.initial_parameters(arrays).real
        del arrays['optimized_parameters']
        carrier, signal, noise = dff.simulate(x, **arrays)
        assert carrier.shape[1] == 3
        """,
        profile="cold-fused",
        timeout=300,
    )
