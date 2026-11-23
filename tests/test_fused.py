"""The ``cold-fused`` profile: simulate and its VJP as two NumPy host callbacks."""

import pytest
from test_cold_profile import _fresh

_CASES = [
    ("voyager", "space_modulation"),
    ("voyager", "amplitude_modulation"),
    ("voyager", "frequency_modulation"),
    ("aligo", "space_modulation"),
    ("aligo", "amplitude_modulation"),
    ("aligo", "frequency_modulation"),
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


def _native_available():
    from differometor_fast import _native

    return _native.available()


@pytest.mark.skipif(not _native_available(), reason="optional native kernel is not built")
def test_native_carrier_sweep_nested_vmap_matches_default():
    _fresh(
        """
        import jax, jax.numpy as jnp, numpy as np
        from differometor import setups
        import differometor_fast as dff
        from differometor_fast import _fused

        setup, pairs = setups.voyager('space_modulation')
        arrays, *_ = dff.run_build_step(setup, [('bs', 'tuning')], jnp.linspace(0.2, 1., 3)[None], pairs)
        x = dff.initial_parameters(arrays).real
        del arrays['optimized_parameters']
        assert _fused.applicable(arrays)
        assert _fused._context(arrays).carrier_rows == 3
        xs = x * (1 + jnp.arange(4).reshape(2, 2, 1) * 1e-6)

        def run(p):
            carrier, signal, noise = dff.simulate(p, **arrays)
            return jnp.mean(jnp.log(noise)), (carrier, signal, noise)

        def batch():
            return jax.jit(jax.vmap(jax.vmap(jax.value_and_grad(run, has_aux=True))))(xs)

        (actual_loss, actual), actual_grad = batch()
        single = jax.jit(jax.value_and_grad(run, has_aux=True))
        for i, j in np.ndindex(xs.shape[:-1]):
            (_, want_outputs), want_grad = single(xs[i, j])
            for got, want in zip(actual, want_outputs):
                np.testing.assert_array_equal(got[i, j], want)
            np.testing.assert_allclose(actual_grad[i, j], want_grad, rtol=1e-13, atol=1e-15)
        dff.configure(profile='default')
        (expected_loss, expected), expected_grad = batch()
        np.testing.assert_allclose(actual_loss, expected_loss, rtol=1e-9)
        for got, want in zip(actual, expected):
            assert float(jnp.linalg.norm(got - want) / jnp.linalg.norm(want)) < 1e-9
        assert float(jnp.linalg.norm(actual_grad - expected_grad) / jnp.linalg.norm(expected_grad)) < 1e-9
        """,
        profile="cold-fused",
        timeout=300,
    )


@pytest.mark.skipif(not _native_available(), reason="optional native kernel is not built")
def test_native_batch_cache_handles_interleaved_forwards_and_pullbacks():
    _fresh(
        """
        import os
        os.environ['DIFFEROMETOR_FAST_NATIVE_THREADS'] = '2'
        import numpy as np
        from differometor import setups
        import differometor_fast as dff
        from differometor_fast import _native

        setup, pairs = setups.aligo('space_modulation')
        arrays, *_ = dff.run_build_step(setup, [('f', 'frequency')], np.array([[30., 90., 300.]]), pairs)
        p = np.asarray(arrays['parameters'])[0].real
        xs = p * (1 + 1e-6 * np.arange(5)[:, None])
        reference, ctx = (_native.Context(arrays) for _ in range(2))
        other_arrays, *_ = dff.run_build_step(setup, [('f', 'frequency')], np.array([[40., 100., 400.]]), pairs)
        other = _native.Context(other_arrays)
        outputs, grads = [], []
        for x in xs:
            carrier, signal, noise = reference.forward(x)
            outputs.append((carrier, signal, noise))
            grads.append(reference.backward(x, np.zeros_like(carrier), np.zeros_like(signal), 1 / noise))
        expected = tuple(np.stack(parts) for parts in zip(*outputs))
        grads = np.stack(grads)

        seen = ctx.forward(xs, retain=True)
        for got, want in zip(seen, expected):
            np.testing.assert_array_equal(got, want)
        cts = (np.zeros_like(seen[0]), np.zeros_like(seen[1]), 1 / seen[2])
        np.testing.assert_array_equal(ctx.backward(xs, *cts), grads)
        ctx.forward(xs[::-1], retain=True)
        np.testing.assert_array_equal(ctx.backward(xs, *cts), grads)
        other.forward(xs, retain=True)
        np.testing.assert_array_equal(ctx.backward(xs, *cts), grads)
        for got, want in zip(ctx.forward(xs), expected):
            np.testing.assert_array_equal(got, want)
        assert ctx.forward(xs[:0])[2].shape == (0, 1, 3)
        """,
        profile="cold-fused",
        timeout=300,
    )


@pytest.mark.skipif(not _native_available(), reason="optional native kernel is not built")
def test_native_multiple_detectors_and_real_parameter_cotangents():
    _fresh(
        """
        import numpy as np
        from differometor import setups
        import differometor_fast as dff
        from differometor_fast import _fused, _native

        setup, pairs = setups.aligo('space_modulation')
        arrays, *_ = dff.run_build_step(setup, [('f', 'frequency')], np.array([[30., 90., 300.]]), pairs)
        p = np.asarray(arrays['parameters'])[0].real
        selector = np.asarray(arrays['noise_selection_vectors'])
        arrays['noise_selection_vectors'] = np.concatenate((selector, 2 * selector))
        used = np.flatnonzero(selector[0, 0])[0]
        parameter = int(arrays['optimized_parameter_indices'][0])
        arrays['qhd_placing_indices'] = np.array([[1, 0, used]])
        arrays['qhd_parameter_indices'] = np.array([parameter])

        native = _fused.Context(arrays)
        assert native._native is not None
        _native.available = lambda: False
        reference = _fused.Context(arrays)
        actual = native.forward(p)
        expected = reference.forward(p)
        assert actual[2].shape == (2, 3)
        for got, want in zip(actual, expected):
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-24)

        ct = (np.zeros_like(actual[0]), np.zeros_like(actual[1]), 1 / actual[2])
        got = native.backward(p, *ct)
        want = reference.backward(p, *ct)
        assert got.dtype == p.dtype
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-8

        # A different design between forward and backward must not reuse stale factors.
        native.forward(p * 1.000001)
        np.testing.assert_array_equal(native.backward(p, *ct), got)

        arrays['noise_selection_vectors'] = selector[:0]
        arrays['qhd_placing_indices'] = np.empty((0, 3), dtype=int)
        arrays['qhd_parameter_indices'] = np.empty(0, dtype=int)
        for ctx in (_native.Context(arrays), _fused.Context(arrays)):
            assert ctx.forward(p)[2].shape == (0, 3)
        """,
        profile="cold-fused",
        timeout=300,
    )
