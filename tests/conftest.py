import functools
import importlib.util
import os
import subprocess
import sys
import textwrap

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "true")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

TOL_LOSS, TOL_GRAD = 1e-12, 1e-9
HAS_JAX = importlib.util.find_spec("jax") is not None

if not HAS_JAX:
    collect_ignore = [
        f"test_{name}.py"
        for name in (
            "band_objective",
            "bands",
            "baseline",
            "cold_profile",
            "default_native",
            "dropin",
            "finesse",
            "footprint",
            "fused",
            "host",
            "host_entries",
            "host_linalg",
            "lean",
            "objective_swap",
            "parity",
            "physics",
            "simulate",
            "static_index",
            "units",
        )
    ]


def fresh(source, *, profile="default", flags="", platforms="cpu", one_core=False, timeout=60):
    env = {
        **os.environ,
        "DIFO_PROFILE": profile,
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


def pytest_report_header(config):
    """Linux caps a process at vm.max_map_count mappings, and XLA:CPU keeps three per compiled
    kernel for the life of the process: the whole suite in one process exceeds the default 65530
    (docs/testing.md). Worker processes (pytest-xdist ``-n``) each get their own budget."""
    try:
        with open("/proc/sys/vm/max_map_count") as f:
            limit = int(f.read())
    except (OSError, ValueError):
        return None
    if limit < 262144 and not getattr(config.option, "numprocesses", None):
        return f"vm.max_map_count={limit}: run the full suite with -n 4; one process aborts in LLVM (docs/testing.md)"
    return None


def pytest_configure(config):
    # A build whose model corrections fail must fail the test, not warn.
    config.addinivalue_line("filterwarnings", "error::difo.physics.ModelWarning")


@pytest.fixture
def legacy_model():
    """``run_build_step`` builds differometor 0.0.5's model: for the regression tests that
    compare a build or a result with the differometor package itself."""
    from difo import _testing

    with _testing.legacy_model():
        yield


@functools.lru_cache(maxsize=None)
def problem(seed):
    """A plain dfbench UIFOProblem (size 3), cached across tests."""
    pytest.importorskip("dfbench")
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    return UIFOProblem(size=3, topology_seed=seed)


def _missing_dfbench(excinfo):
    exc = excinfo.value if excinfo is not None else None
    while exc is not None:
        if isinstance(exc, ModuleNotFoundError) and (exc.name or "").split(".")[0] == "dfbench":
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Without the optional dfbench, tests of the UIFO integration skip instead of failing."""
    report = (yield).get_result()
    if report.failed and _missing_dfbench(call.excinfo):
        report.outcome, report.longrepr = "skipped", (str(item.path), item.location[1], "needs dfbench")


def logit_x(z, bounds):
    import jax.numpy as jnp
    from differometor.utils import sigmoid_bounding

    return np.asarray(sigmoid_bounding(jnp.asarray(z), jnp.asarray(bounds)))


def points(seed, prob, n_rand=2, n_edge=1):
    """The validation protocol's points (bounded x): rand* z ~ N(0, 2^2); edge* half of the
    coordinates saturated, z ~ +-U(15, 27) (near-bound / near-resonance)."""
    rng = np.random.default_rng(seed % 2**32)
    out = {}
    for k in range(n_rand):
        out[f"rand{k}"] = logit_x(rng.normal(0, 2, prob.n_params), prob.bounds)
    for k in range(n_edge):
        z = rng.normal(0, 2, prob.n_params)
        m = rng.random(prob.n_params) < 0.5
        z[m] = rng.choice([-1, 1], m.sum()) * rng.uniform(15, 27, m.sum())
        out[f"edge{k}"] = logit_x(z, prob.bounds)
    return out


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a - b))
