"""Fresh process tests for startup settings and callbacks on the public solver."""

import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from differometor_fast._components import COLD_FUNCTIONS, _cos_asin, upstream


def _fresh(source, *, profile="default", flags="", platforms="cpu", one_core=False, timeout=60):
    env = {
        **os.environ,
        "DIFFEROMETOR_FAST_PROFILE": profile,
        "JAX_PLATFORMS": platforms,
        "JAX_ENABLE_COMPILATION_CACHE": "false",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "XLA_FLAGS": flags,
    }
    pin = (
        """\
import os
if hasattr(os, 'sched_setaffinity'):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
"""
        if one_core
        else ""
    )
    result = subprocess.run(
        [sys.executable, "-c", pin + textwrap.dedent(source)], capture_output=True, text=True, env=env, timeout=timeout
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_environment_profile_merges_flags_before_initialization():
    _fresh(
        """
        import os
        os.sched_getaffinity = lambda pid: set(range(8))
        import jax
        import differometor_fast as dff
        from jax._src import xla_bridge

        assert not xla_bridge.backends_are_initialized()
        assert jax.config.values['jax_cpu_enable_async_dispatch'] is False
        assert os.environ['XLA_FLAGS'] == (
            '--xla_cpu_use_fusion_emitters=true --xla_dump_to=/tmp/--xla_backend_optimization_level '
            '--xla_backend_optimization_level=0'
        )
        assert dff.level_mode('cpu') == 'host'
        assert dff.level_mode('gpu') == 'elementwise'
        assert dff.level_mode('tpu') == 'scatter'
        from differometor_fast import _entries, _profile
        assert _entries.direct_entries_enabled() and _profile.numpy_build()
        dff.configure(profile='default')
        assert dff.level_mode('cpu') == 'scatter'
        assert not _entries.direct_entries_enabled()
        assert _profile.numpy_build()  # the NumPy build is the default in every profile
        """,
        profile="cold",
        flags="--xla_cpu_use_fusion_emitters=true --xla_dump_to=/tmp/--xla_backend_optimization_level",
    )


@pytest.mark.parametrize("cpus", [1, 2, 3])
def test_codegen_split_follows_available_cpus(cpus):
    _fresh(
        f"""
        import os
        os.sched_getaffinity = lambda pid: set(range({cpus}))
        import differometor_fast

        flag = '--xla_cpu_parallel_codegen_split_count=1'
        assert (flag in os.environ['XLA_FLAGS'].split()) == ({cpus} <= 2), os.environ['XLA_FLAGS']
        """,
        profile="cold",
    )


def test_explicit_codegen_split_takes_precedence():
    _fresh(
        """
        import os
        os.sched_getaffinity = lambda pid: {0}
        import differometor_fast

        assert os.environ['XLA_FLAGS'].split()[0] == '--xla_cpu_parallel_codegen_split_count=8'
        assert os.environ['XLA_FLAGS'].count('parallel_codegen_split_count') == 1
        """,
        profile="cold",
        flags="--xla_cpu_parallel_codegen_split_count=8",
    )


def test_late_configuration_warns_and_uses_the_callback_free_loop():
    _fresh(
        """
        import os
        import warnings
        import jax
        import differometor_fast as dff

        jax.devices('cpu')
        before = jax.config.values['jax_cpu_enable_async_dispatch']
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            dff.configure(profile='cold')
        assert any('backend already initialized' in str(w.message) and 'skipped' in str(w.message) for w in caught)
        assert os.environ['XLA_FLAGS'] == '--xla_cpu_multi_thread_eigen=false'
        assert jax.config.values['jax_cpu_enable_async_dispatch'] == before
        assert dff.level_mode('cpu') == 'loop'
        """,
        flags="--xla_cpu_multi_thread_eigen=false",
    )


@pytest.mark.parametrize("platform", ["cuda", "tpu"])
def test_accelerator_requested_preserves_flags_and_level_mode(platform):
    _fresh(
        """
        import os
        import differometor_fast as dff

        assert os.environ['XLA_FLAGS'] == ''
        assert dff.level_mode('gpu') == 'elementwise'
        assert dff.level_mode('tpu') == 'scatter'
        assert dff.level_mode('cpu') == 'loop'
        """,
        profile="cold",
        platforms=f"{platform},cpu",
    )


def test_callback_without_vmap_support_uses_loop():
    _fresh(
        """
        import jax
        import differometor_fast as dff

        def unbatchable_callback(callback, result_shape_dtypes, *args):
            raise AssertionError('profile selected a callback with no vmap support')

        jax.pure_callback = unbatchable_callback
        dff.configure(profile='cold')
        assert dff.level_mode('cpu') == 'loop'
        """,
    )


def test_projection_and_jvp_match_complex_incidence_branches():
    # Above the critical angle, the real cut and each side select different signs.
    sine = jnp.asarray([0j, -0.9 + 0j, 0.707 + 0j, 0.99999 + 0j, 1.4 + 0j, -1.4 + 0j, 1.4 + 0.01j, 1.4 - 0.01j])
    tangent = jnp.full_like(sine, 0.8 + 0.3j)
    for got, want in zip(
        jax.jvp(_cos_asin, (sine,), (tangent,)),
        jax.jvp(lambda x: jnp.cos(jnp.arcsin(x)), (sine,), (tangent,)),
    ):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)


def test_cold_components_match_upstream():
    cases = {
        upstream.force_calculation_right: [45, 1, 1.45],
        upstream.surface: [0.005, 0.82, 34, 101, 1, 1.45, 45],
        upstream.corrected_optomechanical_phase_right: [101, 34, 0.82, 0.005, 1, 1.45, 45],
    }
    for function, parameters in cases.items():
        x = jnp.array(parameters, dtype=jnp.complex128)
        cold = COLD_FUNCTIONS[upstream.FUNCTIONS.index(function)]
        assert cold is not function
        np.testing.assert_allclose(jax.jit(cold)(x), jax.jit(function)(x), rtol=1e-12)


def test_single_core_host_simulation_repeated_with_vmap_and_grad():
    _fresh(
        """
        import sys
        import jax
        import jax.numpy as jnp
        import numpy as np
        from differometor import setups
        import differometor_fast as dff

        dff.configure(profile='cold')
        assert jax.config.values['jax_cpu_enable_async_dispatch'] is False
        assert dff.level_mode('cpu') == 'host'
        setup, pairs = setups.voyager('space_modulation')
        arrays, *_ = dff.run_build_step(setup, [('f', 'frequency')], jnp.array([[50., 100.]]), pairs)
        x = dff.initial_parameters(arrays).real
        del arrays['optimized_parameters']

        def loss(p):
            _, _, noise = dff.simulate(p, **arrays)
            return jnp.mean(jnp.log(noise))

        sample = jnp.stack((x, x))
        lowered = jax.jit(jax.vmap(jax.value_and_grad(loss))).lower(sample)
        text = lowered.as_text()
        assert 'callback' in text
        # Lowering a LAPACK call makes jaxlib import SciPy; the host callbacks do that work.
        assert 'lapack' not in text and 'triangular_solve' not in text
        assert not any(name == 'scipy' or name.startswith('scipy.') for name in sys.modules)
        evaluate = lowered.compile()
        outputs = []
        for i in range(8):
            pending = evaluate(sample)
            # Compile a different graph before blocking, the original deadlock pattern.
            jax.jit(lambda y: y + i).lower(x).compile()
            outputs.append(jax.device_get(pending))

        dff.configure(profile='default')
        expected = jax.device_get(jax.jit(jax.vmap(jax.value_and_grad(lambda p: loss(p))))(sample))
        for value, grad in outputs:
            np.testing.assert_allclose(value, expected[0], rtol=1e-12)
            np.testing.assert_allclose(grad, expected[1], rtol=1e-8, atol=1e-12 * np.abs(expected[1]).max())
        """,
        one_core=True,
        flags="--xla_cpu_multi_thread_eigen=false",
        timeout=120,
    )


def _builds(setup_case):
    from differometor import setups

    name, kwargs = setup_case
    setup, pairs = getattr(setups, name)(**kwargs)
    freqs = jnp.asarray(np.geomspace(20, 5000, 5)[None])
    return setup, pairs, freqs


_SETUPS = [
    ("voyager", {"mode": "space_modulation"}),
    ("voyager", {"mode": "frequency_modulation"}),
    ("voyager", {"mode": "amplitude_modulation"}),
    ("aligo", {"mode": "space_modulation"}),
    ("aligo", {"mode": "amplitude_modulation"}),
    ("uifo", {"size": 3, "random": True, "random_seed": 7}),
]


@pytest.mark.parametrize("setup_case", _SETUPS, ids=lambda c: f"{c[0]}-{next(iter(c[1].values()))}")
def test_cold_numpy_build_matches_jax_build(monkeypatch, setup_case, legacy_model):
    """The NumPy build of differometor's model equals the differometor package's JAX build."""
    from differometor.simulate import run_build_step as reference

    import differometor_fast as dff
    import differometor_fast.build
    import differometor_fast.components
    from differometor_fast import _profile

    setup, pairs, freqs = _builds(setup_case)
    expected = reference(setup, [("f", "frequency")], freqs, pairs)
    monkeypatch.setattr(_profile, "numpy_build", lambda: True)
    setup, pairs, freqs = _builds(setup_case)
    got = dff.run_build_step(setup, [("f", "frequency")], freqs, pairs)
    assert differometor_fast.build.jnp is jnp and differometor_fast.components.jnp is jnp
    assert jax.tree.structure(got) == jax.tree.structure(expected)
    for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(expected), jax.tree.leaves(got)):
        assert type(a) is type(b)
        if not isinstance(a, jax.Array):
            assert a == b
            continue
        assert a.dtype == b.dtype and a.shape == b.shape
        if "linking_function_indices" in jax.tree_util.keystr(path):
            continue  # the LINKING_FUNCTIONS list grows with every build
        if jnp.issubdtype(a.dtype, jnp.inexact):
            # NumPy and XLA may round elementary functions differently (voyager: 1 ulp).
            np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=4e-16, atol=0)
        else:
            np.testing.assert_array_equal(np.asarray(b), np.asarray(a))


def test_cold_numpy_build_falls_back_to_jax(monkeypatch):
    import differometor_fast as dff
    import differometor_fast.build as builder
    from differometor_fast import _profile

    monkeypatch.setattr(_profile, "numpy_build", lambda: True)
    original = builder.prepare_arrays

    def jax_only(*args, **kwargs):
        if builder.jnp is np:
            raise TypeError("needs jax.numpy")
        return original(*args, **kwargs)

    monkeypatch.setattr(builder, "prepare_arrays", jax_only)
    setup, pairs, freqs = _builds(_SETUPS[0])
    arrays, *_ = dff.run_build_step(setup, [("f", "frequency")], freqs, pairs)
    assert builder.jnp is jnp
    assert isinstance(arrays["parameters"], jax.Array)


def test_host_entries_only_in_cold_host_profile():
    _fresh(
        """
        import differometor_fast as dff
        from differometor_fast import _profile
        assert _profile.host_entries_enabled() is False
        dff.configure(profile='cold-host')
        assert _profile.host_entries_enabled() is True
        assert _profile.numpy_build() and dff.level_mode('cpu') == 'host'
        dff.configure(profile='cold')
        assert _profile.host_entries_enabled() is False and _profile.numpy_build()
        dff.configure(profile='default')
        assert _profile.numpy_build() and dff.level_mode('cpu') == 'scatter'
        dff.configure(build='jax')
        assert not _profile.numpy_build()
        try:
            dff.configure(profile='bogus')
        except ValueError:
            pass
        else:
            raise AssertionError('invalid profile accepted')
        """,
        profile="cold",
    )
    _fresh(
        """
        from differometor_fast import _profile
        assert _profile.host_entries_enabled() is True
        """,
        profile="cold-host",
    )


def test_cold_hessian_vector_product_matches_default():
    # The cold programs use the gather-only static takes and segment sums (_static_index);
    # forward-over-reverse differentiates their transposes.
    _fresh(
        """
        import jax
        import jax.numpy as jnp
        import numpy as np
        from differometor import setups
        import differometor_fast as dff
        from differometor_fast import _profile

        dff.configure(profile='cold')
        setup, pairs = setups.voyager('space_modulation')
        arrays, *_ = dff.run_build_step(setup, [('f', 'frequency')], jnp.array([[50., 100., 400.]]), pairs)
        x = dff.initial_parameters(arrays).real
        del arrays['optimized_parameters']
        tangent = jnp.cos(jnp.arange(x.size, dtype=x.dtype))

        def loss(p):
            _, _, noise = dff.simulate(p, **arrays)
            return jnp.mean(jnp.log(noise))

        def hvp(p):
            return jax.jvp(jax.grad(loss), (p,), (tangent,))

        assert _profile.gather_transposes()
        assert 'static_take' in str(jax.make_jaxpr(jax.grad(loss))(x))
        got = jax.device_get(jax.jit(lambda p: hvp(p))(x))
        dff.configure(profile='default')  # a new function: jit caches traces per function
        assert not _profile.gather_transposes()
        assert 'static_take' not in str(jax.make_jaxpr(jax.grad(lambda p: loss(p)))(x))
        expected = jax.device_get(jax.jit(lambda p: hvp(p))(x))
        assert not np.array_equal(got[1], expected[1])  # different programs, round-off apart
        for g, e in zip(got, expected):
            np.testing.assert_allclose(g, e, rtol=1e-9, atol=1e-10 * np.abs(e).max())
        """,
        profile="cold",
        timeout=180,
    )
