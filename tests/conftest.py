import functools
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax.config.update("jax_enable_x64", True)

TOL_LOSS, TOL_GRAD = 1e-12, 1e-9


def pytest_configure(config):
    # A build whose model corrections fail must fail the test, not warn.
    config.addinivalue_line("filterwarnings", "error::differometor_fast.physics.ModelWarning")


@pytest.fixture
def legacy_model():
    """``run_build_step`` builds differometor 0.0.5's model: for the regression tests that
    compare a build or a result with the differometor package itself."""
    from differometor_fast import _testing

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
