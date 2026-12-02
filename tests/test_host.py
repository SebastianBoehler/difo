"""The host route: concrete ``simulate`` calls in NumPy, the JAX-free API and the lazy import."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import rel
from differometor import setups
from test_cold_profile import _fresh

import difo
from difo import _host, _lazy, _native, _profile, dropin

_CASES = [
    ("voyager", "space_modulation"),
    ("voyager", "amplitude_modulation"),
    ("voyager", "frequency_modulation"),
    ("aligo", "space_modulation"),
    ("aligo", "amplitude_modulation"),
    ("aligo", "frequency_modulation"),
]


@pytest.fixture(autouse=True)
def _enable_host_route(monkeypatch):
    monkeypatch.setattr(_profile, "_eager", "host")


def _build(name, mode, count=23, changing=(("f", "frequency"),), values=None):
    setup, pairs = getattr(setups, name)(mode)
    values = np.logspace(1, 3.7, count)[None] if values is None else values
    arrays, *_ = difo.run_build_step(setup, list(changing), values, pairs)
    arrays.pop("optimized_parameters")
    x = np.asarray(difo.initial_parameters(arrays)).real
    return arrays, x * (1 + 1e-3 * np.random.default_rng(0).normal(size=x.shape))


def _engine(arrays, x):
    """The JAX engine under jit (never the host route)."""
    return jax.jit(lambda p: difo.fast_simulate(optimized_parameters=p, **arrays))(jnp.asarray(x))


def _cotangents(outputs, seed=1):
    rng = np.random.default_rng(seed)
    carrier, signal, noise = (np.asarray(o) for o in outputs)
    return (
        (rng.normal(size=carrier.shape) + 1j * rng.normal(size=carrier.shape)) / np.abs(carrier).max(),
        (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)) / np.abs(signal).max(),
        rng.normal(size=noise.shape) / noise,
    )


@pytest.mark.parametrize("name,mode", _CASES)
def test_concrete_simulate_runs_on_the_host_and_matches_the_engine(name, mode, monkeypatch):
    arrays, x = _build(name, mode)
    want = _engine(arrays, x)
    calls = []
    original = _host.simulate
    monkeypatch.setattr(_host, "simulate", lambda *a: calls.append(1) or original(*a))
    got = difo.simulate(x, **arrays)
    assert calls == [1]
    for a, b in zip(got, want):
        assert isinstance(a, jax.Array) and a.shape == b.shape and a.dtype == b.dtype
        assert rel(np.asarray(a).view(float), np.asarray(b).view(float)) < 1e-9


@pytest.mark.parametrize("name,mode", _CASES)
def test_host_pullback_matches_the_engine_vjp(name, mode):
    arrays, x = _build(name, mode)
    outputs, pullback = difo.host.simulate_with_pullback(x, arrays)
    assert all(isinstance(o, np.ndarray) for o in outputs)
    cotangents = _cotangents(outputs)
    got = pullback(cotangents)
    want = jax.vjp(lambda p: difo.fast_simulate(optimized_parameters=p, **arrays), jnp.asarray(x))[1](
        tuple(jnp.asarray(c) for c in cotangents)
    )[0]
    assert got.shape == x.shape and got.dtype == np.float64
    assert rel(got, want) < 1e-8
    # A complex parameter vector gets the complex cotangent (JAX's convention).
    _, complex_pullback = difo.host.simulate_with_pullback(x.astype(complex), arrays)
    complex_want = jax.vjp(lambda p: difo.fast_simulate(optimized_parameters=p, **arrays), jnp.asarray(x, complex))[1](
        tuple(jnp.asarray(c) for c in cotangents)
    )[0]
    assert rel(complex_pullback(cotangents).view(float), np.asarray(complex_want).view(float)) < 1e-8


def test_traced_calls_and_other_options_keep_the_jax_engine(monkeypatch):
    arrays, x = _build("voyager", "space_modulation", count=5)
    calls = []
    original = _host.simulate
    monkeypatch.setattr(_host, "simulate", lambda *a: calls.append(1) or original(*a))
    jax.jit(lambda p: difo.simulate(p, **arrays))(jnp.asarray(x))
    jax.grad(lambda p: jnp.sum(difo.simulate(p, **arrays)[2]))(jnp.asarray(x))
    assert calls == []
    difo.configure(eager="jax")
    try:
        assert not dropin._host_route(x, arrays)
    finally:
        difo.configure(eager="host")
    old = difo.set_simulate_options(kind="dense")
    try:
        assert not dropin._host_route(x, arrays)
    finally:
        difo.set_simulate_options(**old)
    assert dropin._host_route(x, arrays)
    # A carrier sweep has several carrier rows: the JAX engine solves it, unless the native
    # kernel (which covers carrier sweeps) is built.
    sweep, xs = _build(
        "voyager", "space_modulation", changing=(("bs", "tuning"),), values=np.linspace(0.2, 1.0, 3)[None]
    )
    native = _native.available()
    assert dropin._host_route(xs, sweep) == native
    got = difo.simulate(xs, **sweep)
    assert got[0].shape[1] == 3 and calls == [1] * native
    for a, b in zip(got, _engine(sweep, xs)):
        assert a.shape == b.shape and rel(np.asarray(a).view(float), np.asarray(b).view(float)) < 1e-9


def test_engine_constants_match_the_dropin_defaults():
    from difo import _engine

    assert dropin._DEFAULT_OPTIONS == {
        "kind": "root",
        "carrier_refine": _engine.CARRIER_REFINE,
        "core_refine": _engine.CORE_REFINE,
    }
    assert dropin.KINDS == _engine.KINDS == difo.KINDS


@pytest.mark.parametrize(
    "function,reference,on_host",
    [
        (np.sqrt, jnp.sqrt, True),
        (jnp.sqrt, jnp.sqrt, True),
        (lambda v: 0.5 * v**2 + 1 / v, None, True),
        (lambda v: np.exp(-v) * np.cos(2 * v) / np.sqrt(v), lambda v: jnp.exp(-v) * jnp.cos(2 * v) / jnp.sqrt(v), True),
        (lambda v: jnp.exp(-v) * jnp.cos(v), None, False),
        (lambda v: 3.0, lambda v: 3.0 + 0 * v, True),
        (lambda v: v**0, None, True),
        (lambda v: v**1 + v**2, None, True),
    ],
    ids=["np.sqrt", "jnp.sqrt", "arithmetic", "numpy-ufuncs", "jax-only", "constant", "power-zero", "powers"],
)
def test_linking_functions_and_their_transposes(function, reference, on_host):
    link = _host._Link(function, np.arange(3))
    values = np.array([0.7, 1.3, 2.1], np.complex128)
    out, state = link.evaluate(values)
    assert isinstance(state, np.ndarray) == on_host
    want, pullback = jax.vjp(jax.vmap(reference or function), jnp.asarray(values))
    np.testing.assert_allclose(out, want, rtol=1e-14)
    cotangent = np.array([1.0 + 2j, -0.5j, 0.25], np.complex128)
    np.testing.assert_allclose(link.transpose(state, cotangent), pullback(jnp.asarray(cotangent))[0], rtol=1e-13)


@pytest.mark.parametrize(
    "function", [lambda v: v**0, lambda v: v**1 + v**2, lambda v: 2 * v], ids=["p0", "p1p2", "linear"]
)
def test_linking_function_derivative_at_zero(function):
    link = _host._Link(function, np.arange(2))
    values = np.array([0.0, 0.0], np.complex128)
    out, state = link.evaluate(values)
    want, pullback = jax.vjp(jax.vmap(function), jnp.asarray(values))
    cotangent = np.array([1.0 + 2j, -0.5j], np.complex128)
    got = link.transpose(state, cotangent)
    assert np.all(np.isfinite(got)) and isinstance(state, np.ndarray)
    np.testing.assert_allclose(out, want, atol=0)
    np.testing.assert_allclose(got, pullback(jnp.asarray(cotangent))[0], atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
def test_pullback_has_the_dtype_of_the_parameters(dtype):
    arrays, x = _build("aligo", "space_modulation", count=5)
    outputs, pullback = difo.host.simulate_with_pullback(x.astype(dtype), arrays)
    gradient = pullback((np.zeros_like(outputs[0]), np.zeros_like(outputs[1]), 1 / outputs[2]))
    assert gradient.dtype == dtype and gradient.shape == x.shape and np.all(np.isfinite(gradient))


def test_linked_parameters_use_the_numpy_rule():
    # Voyager links each signal amplitude to the square root of a laser power.
    arrays, x = _build("voyager", "amplitude_modulation", count=5)
    front = _host.front(arrays)
    assert front.li.size and all(link.host is not None for link in front.links)
    row, states = front.row(x)
    assert all(isinstance(state, np.ndarray) for state in states)  # no JAX fallback
    np.testing.assert_allclose(row[front.itl], np.sqrt(row[front.li]), rtol=1e-15)
    bar = np.zeros(row.shape, np.complex128)
    bar[front.itl] = 1.0
    got = front.transpose(x, states, bar)
    want = np.zeros(x.shape)
    position = {int(p): int(v) for p, v in zip(front.opi, front.ovi)}
    for parameter, slope in zip(front.li, 0.5 / np.sqrt(row[front.li])):
        if int(parameter) in position:
            want[position[int(parameter)]] += slope.real
    np.testing.assert_allclose(got, want, rtol=1e-14)
    assert np.any(got != 0)


def test_device_option_without_a_gpu_falls_back():
    try:
        has_gpu = bool(jax.devices("gpu"))
    except RuntimeError:
        has_gpu = False
    if has_gpu:
        pytest.skip("a GPU backend is present")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        difo.configure(device="gpu")
    assert any("no GPU backend" in str(w.message) for w in caught)
    assert _profile.device() == "auto" and _profile.gpu_device() is None and _profile.eager_host()
    with pytest.raises(ValueError):
        difo.configure(device="tpu")


def test_device_gpu_keeps_simulate_in_jax_on_the_gpu():
    try:
        devices = jax.devices("gpu")
    except RuntimeError:
        devices = []
    if not devices:
        pytest.skip("needs a GPU backend")
    arrays, x = _build("voyager", "space_modulation", count=5)
    want = difo.simulate(x, **arrays)  # host route
    difo.configure(device="gpu")
    try:
        assert not _profile.eager_host() and not dropin._host_route(x, arrays)
        got = difo.simulate(x, **arrays)
        assert all(devices[0] in o.devices() for o in got)
        xs = jnp.stack([jnp.asarray(x), jnp.asarray(x) * (1 + 1e-6)])
        batched = jax.jit(jax.vmap(lambda p: difo.simulate(p, **arrays)[2]))(xs)
        assert devices[0] in batched.devices()
        for a, b in zip(got, want):
            assert rel(np.asarray(a).view(float), np.asarray(b).view(float)) < 1e-9
        assert rel(batched[0], want[2]) < 1e-9
    finally:
        difo.configure(device="auto")


def test_package_import_and_host_path_never_import_jax():
    _fresh(
        """
        import sys
        import difo
        assert 'jax' not in sys.modules and 'plotly' not in sys.modules
        difo.configure(eager='host')
        import numpy as np
        from difo import setups

        setup, pairs = setups.voyager('amplitude_modulation')
        arrays, ports, *_ = difo.run_build_step(setup, [('f', 'frequency')], np.logspace(1, 3, 7)[None], pairs)
        assert all(isinstance(v, np.ndarray) for v in arrays.values() if v is not None)
        arrays['optimized_parameters'] = difo.initial_parameters(arrays)
        carrier, signal, noise = difo.simulate(**arrays)
        assert carrier.shape[1] == 1 and signal.shape[1] == 7 and noise.shape == (7,)
        carrier, signal, noise, *ports = difo.run(setup, [('f', 'frequency')], np.logspace(1, 3, 7)[None], pairs)
        x = arrays.pop('optimized_parameters').real
        outputs, pullback = difo.host.simulate_with_pullback(x, arrays)
        gradient = pullback((np.zeros_like(outputs[0]), np.zeros_like(outputs[1]), 1 / outputs[2]))
        assert gradient.shape == x.shape and np.all(np.isfinite(gradient)) and np.any(gradient != 0)
        power = difo.power_detector(carrier)
        detected = difo.signal_detector(carrier[:, 0], signal[:, 0])
        assert isinstance(power, np.ndarray) and isinstance(detected, np.ndarray)
        assert isinstance(setup, difo.Setup)
        assert 'jax' not in sys.modules and 'plotly' not in sys.modules, sorted(m for m in sys.modules if 'jax' in m)[:5]

        # The same arrays under jit afterwards: JAX loads now, in x64, and agrees.
        import jax, jax.numpy as jnp
        assert jax.config.jax_enable_x64 and jnp.ones(1).dtype == jnp.float64
        jitted = jax.jit(lambda p: difo.fast_simulate(optimized_parameters=p, **arrays))(jnp.asarray(x))
        assert difo.build.jnp is jnp and difo.components.jnp is jnp and difo.utils.jnp is jnp
        for a, b in zip(jitted, outputs):
            assert float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b)) < 1e-9
        assert isinstance(difo.simulate(x, **arrays)[2], jax.Array)  # JAX arrays once JAX is loaded
        dense = difo.dropin.REFERENCE_SIMULATE(optimized_parameters=jnp.asarray(x), **{k: jnp.asarray(v) for k, v in arrays.items()})
        assert float(jnp.linalg.norm(dense[2] - outputs[2]) / jnp.linalg.norm(outputs[2])) < 1e-6
        assert 'differometor' not in sys.modules and 'plotly' not in sys.modules
        """,
        timeout=300,
    )


def test_the_differometor_package_next_to_this_one():
    """Both packages in one process: separate modules, one registry of linking functions, and
    setups and arrays of either run here."""
    _fresh(
        """
        import sys
        import numpy as np
        import difo
        from difo import _native
        assert 'differometor' not in sys.modules and 'jax' not in sys.modules
        setup, pairs = difo.setups.voyager('amplitude_modulation')       # registers linking functions here
        ours = difo.run(setup, [('f', 'frequency')], np.array([[30., 300.]]))
        assert 'differometor' not in sys.modules
        # The default profile can use JAX to solve Voyager when the native kernel is absent.
        if _native.available():
            assert 'jax' not in sys.modules
        import differometor
        import jax.numpy as jnp
        assert differometor.Setup is not difo.Setup and differometor.simulate is not difo.simulate
        theirs_setup, _ = differometor.setups.voyager('amplitude_modulation')
        arrays, *_ = differometor.run_build_step(theirs_setup, [('f', 'frequency')], jnp.array([[30., 300.]]))
        assert differometor.build.LINKING_FUNCTIONS is difo.build.LINKING_FUNCTIONS
        carrier, signal, noise = differometor.simulate(**arrays)
        mine = difo.simulate(**arrays)                                   # differometor's arrays on this engine
        assert float(jnp.linalg.norm(mine[1] - signal) / jnp.linalg.norm(signal)) < 1e-6
        built_here = difo.run(theirs_setup, [('f', 'frequency')], np.array([[30., 300.]]))  # differometor's Setup
        assert float(jnp.linalg.norm(built_here[2] - ours[2]) / jnp.linalg.norm(ours[2])) < 1e-12
        with difo.patch_differometor():
            assert differometor.simulate is difo.simulate and difo.differometor_patched()
            assert differometor.run_build_step is difo.run_build_step
            fast = differometor.run(theirs_setup, [('f', 'frequency')], jnp.array([[30., 300.]]))
        assert not difo.differometor_patched()
        assert float(jnp.linalg.norm(fast[2] - ours[2]) / jnp.linalg.norm(ours[2])) < 1e-12
        assert float(jnp.linalg.norm(fast[2] - noise) / jnp.linalg.norm(noise)) < 1e-6
        """,
        timeout=300,
    )


def test_simulate_stays_the_function_and_lazy_names_resolve():
    _fresh(
        """
        import sys, types
        import difo
        import difo.simulate as module_or_function
        from difo.simulate import fast_simulate
        assert callable(difo.simulate) and not isinstance(difo.simulate, types.ModuleType)
        assert module_or_function is difo.simulate and fast_simulate is difo.fast_simulate
        assert difo.simulate.__module__ == 'difo.dropin'
        assert set(difo.__all__) <= set(dir(difo))
        missing = [name for name in difo.__all__ if name not in ('make_fast_objective', 'make_fast_problem') and not hasattr(difo, name)]
        assert not missing, missing
        assert difo.__version__ and difo.host.simulate and difo.grids.grid_ids()
        try:
            difo.no_such_name
        except AttributeError:
            pass
        else:
            raise AssertionError('missing attribute did not raise')
        """,
        timeout=300,
    )


def test_importing_after_jax_configures_it_immediately():
    _fresh(
        """
        import sys
        import jax
        import difo
        assert jax.config.jax_enable_x64
        import jax.numpy as jnp
        assert difo.build.jnp is jnp and difo.setups.jnp is jnp
        assert 'differometor' not in sys.modules
        """,
        timeout=120,
    )


def test_lazy_stand_ins_do_not_import_jax_for_introspection():
    module = _lazy.Module("difo_no_such_module")
    assert not hasattr(module, "__wrapped__")
    assert "lazy module" in repr(module)
    assert _lazy.loaded() and not _lazy.is_tracer(1.0)


def test_fast_build_matches_dfbench_construction(legacy_model):
    """With differometor's model the fast construction equals dfbench's own."""
    from conftest import problem
    from differometor.utils import sigmoid_bounding

    seed = 1491006541
    plain = problem(seed)
    fast = difo.make_uifo_problem(size=3, topology_seed=seed)
    assert type(fast) is type(plain)
    for a, b in zip(jax.tree.leaves(fast._target_sensitivities), jax.tree.leaves(plain._target_sensitivities)):
        assert rel(a, b) < 1e-9
    for which in ("_q_arrays", "_ampl_arrays", "_freq_arrays"):
        built, want = getattr(fast, which), getattr(plain, which)
        assert built.keys() == want.keys()
        for key, value in want.items():
            if value is None or key == "linking_function_indices":  # the registry grows with every build
                continue
            assert isinstance(built[key], jax.Array) and built[key].dtype == value.dtype
            np.testing.assert_allclose(np.asarray(built[key]), np.asarray(value), rtol=4e-16, atol=0)
    x = sigmoid_bounding(jnp.asarray(np.random.default_rng(0).normal(0, 2, plain.n_params)), jnp.asarray(plain.bounds))
    assert abs(float(fast.objective_function(x)) - float(plain.objective_function(x))) < 1e-9 * abs(
        float(plain.objective_function(x))
    )
    import dfbench.problems.uifo.uifo_problem as up
    from differometor.simulate import run_build_step, run_setups

    assert up.run_build_step is run_build_step and up.run_setups is run_setups  # restored


def test_host_failure_falls_back_to_the_jax_engine(monkeypatch):
    arrays, x = _build("aligo", "space_modulation", count=5)
    want = _engine(arrays, x)

    def broken(a):
        raise AttributeError("module has no attribute 'tan'")

    monkeypatch.setattr(_host._fused, "Context", broken)
    with pytest.warns(UserWarning, match="host route failed"):
        got = difo.simulate(x, **arrays)
    for a, b in zip(got, want):
        assert rel(np.asarray(a).view(float), np.asarray(b).view(float)) < 1e-9
    # The failure is remembered: later calls go straight to the JAX engine.
    assert not _host.applicable(arrays) and not dropin._host_route(x, arrays)
    with pytest.raises(_host.Unsupported):
        _host.front(arrays)


@pytest.mark.skipif(not _native.available(), reason="needs the native kernel")
@pytest.mark.parametrize("name,mode", [("aligo", "amplitude_modulation"), ("voyager", "space_modulation")])
def test_native_kernel_matches_the_numpy_engine_on_a_frequency_sweep(name, mode, monkeypatch):
    """The kernel evaluates and differentiates the sweep-independent instructions of a swept
    entry once per design; the NumPy engine evaluates every entry at every frequency. Real and
    complex parameter rows, values and pullbacks."""
    arrays, x = _build(name, mode, count=17)
    # inside the physical range (no reflectivity above one), where a real row stays real
    x = np.asarray(difo.initial_parameters(arrays)).real
    x = x * (1 - 1e-3 * np.abs(np.random.default_rng(0).normal(size=x.shape)))
    row = _host.front(arrays).row(x)[0]
    assert _host._forward(_host.front(arrays).context, row, True)[1].dtype == np.float64
    results = {}
    for backend in ("native", "numpy"):
        if backend == "numpy":
            monkeypatch.setattr(_native, "available", lambda: False)
            monkeypatch.setattr(_native, "supports", lambda *args, **kwargs: False)
        _host.clear()
        assert (_host.front(arrays).context._native is None) == (backend == "numpy")
        for kind, point in (("real", x), ("complex", x.astype(complex))):
            outputs, pullback = _host.simulate_with_pullback(point, arrays)
            results[backend, kind] = (*outputs, pullback(_cotangents(outputs)))
    _host.clear()
    tolerance = 1e-8 if name == "voyager" else 1e-10  # Voyager's signal solve is the limit
    for kind in ("real", "complex"):
        for ours, theirs in zip(results["native", kind], results["numpy", kind]):
            assert rel(np.asarray(ours).view(float), np.asarray(theirs).view(float)) < tolerance
    for ours, theirs in zip(results["native", "real"], results["native", "complex"]):
        assert rel(np.real(ours), np.real(theirs)) < tolerance


@pytest.mark.parametrize(
    "batched",
    [
        pytest.param(False, id="single-design"),
        pytest.param(
            True, id="native-batch", marks=pytest.mark.skipif(not _native.available(), reason="needs the native kernel")
        ),
    ],
)
def test_cached_build_arrays_cannot_change_in_place(batched):
    """The plan caches key build arrays by identity. Without JAX loaded the arrays are NumPy
    arrays, and an in-place edit (a new frequency sweep written into the same array) used to
    return the previous sweep's results. Cached arrays are read-only, as JAX arrays are."""
    _fresh(
        f"""
import sys
import numpy as np
import difo
# Exercise the host plan cache even on a JAX-enabled install without the native kernel.
difo.configure(eager='host')
setup, pairs = difo.setups.aligo()[:2]
frequencies = np.geomspace(5, 5000, 6)
arrays = difo.run_build_step(setup, [('f', 'frequency')], frequencies, pairs)[0]
assert 'jax' not in sys.modules and isinstance(arrays['signal_changing_values'], np.ndarray)
def simulate_noise(build):
    if {batched}:
        x = np.asarray(difo.initial_parameters(build)).real
        return difo.simulate_batch(x[None], build)[2]
    return difo.simulate(**build)[2]

assert isinstance(simulate_noise(arrays), np.ndarray) and 'jax' not in sys.modules
for name in ('signal_changing_values', 'carrier_changing_values', 'parameters', 'signal_matrix'):
    try:
        arrays[name][...] = 0
    except ValueError:
        pass
    else:
        raise AssertionError(f'{{name}} changed in place under a cached plan')
# a copy is a new key: it is planned afresh and is writable
fresh = {{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arrays.items()}}
fresh['signal_changing_values'][...] *= 2
moved = difo.run_build_step(setup, [('f', 'frequency')], 2 * frequencies, pairs)[0]
np.testing.assert_array_equal(simulate_noise(fresh), simulate_noise(moved))
""",
        profile="auto",
    )
