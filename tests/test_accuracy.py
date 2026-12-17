"""Accuracy against the extended-precision truth, pinned (``docs/accuracy.md``).

``tests/data/accuracy_truth.json`` holds, for each case at 9 frequencies, the truth of
difo's model (every solve refined to the correctly rounded solution of the float64 system,
``scripts/accuracy_truth.py``), the gradient of the mean log sensitivity, the errors each
engine reached when it was recorded, and the problem's conditioning (how much the outputs
move when the inputs move by one unit in the last place). Written by
``scripts/accuracy_matrix.py --points 9 --conditioning --record tests/data/accuracy_truth.json``.

Each engine must stay within ten times the error it reached. On another platform it may also
reach the conditioning: a different libm rounds a component function differently, and that
moves an ill-conditioned output by up to its conditioning; nothing more accurate than that is
meaningful in float64. Needs neither Finesse nor SciPy. The live test below solves the
same systems as the NumPy engine with SciPy and needs no recorded values.
"""

from __future__ import annotations

import json
import platform
import sys
import warnings
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

RECORD = json.loads((Path(__file__).parent / "data" / "accuracy_truth.json").read_text())
DATA = RECORD["cases"]
# On the platform that recorded the truth (same libm, same assembly) every engine must stay
# within ten times what it reached; elsewhere also within the problem's conditioning.
SAME_PLATFORM = RECORD["platform"] == f"{sys.platform}-{platform.machine()}"
QUANTITIES = ("power", "signal", "noise", "sensitivity")
ENGINES = ("native", "numpy", "jax")


def _complex(stored, like):
    a = np.asarray(stored, float)
    return a[0] + 1j * a[1] if np.iscomplexobj(like) else a


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((a == 0) & (b == 0), 0.0, np.abs(a - b) / np.abs(b))
    return float(np.max(r))


def _engine_available(engine):
    if engine == "native":
        from difo import _native

        return _native.available()
    if engine == "jax":
        return find_spec("jax") is not None
    return True


def _run(engine, case, points, design):
    import accuracy_matrix as M

    arrays, ports, x0 = M.build(case, points)
    # the recorded design: a saturated one comes from exp(), which another libm rounds differently
    np.testing.assert_allclose(x0, design, rtol=1e-13, atol=0)
    x0 = design
    if engine == "jax":
        out, value, grad, _ = M.run_jax(arrays, x0, ports)
    else:
        if engine == "numpy" and not M._numpy_applicable(arrays):
            pytest.skip("carrier sweep: the NumPy kernel solves one carrier point")
        out, value, grad, _ = M.run_host(arrays, x0, ports, numpy=engine == "numpy")
    return M.readout(*out, ports), value, grad, x0


@pytest.mark.parametrize("engine", ["native", "numpy", pytest.param("jax", marks=pytest.mark.slow)])
@pytest.mark.parametrize("key", sorted(DATA))
def test_engine_against_recorded_truth(key, engine):
    entry = DATA[key]
    if engine not in entry["errors"]:
        pytest.skip(f"{engine} does not run {entry['case']}")
    if not _engine_available(engine):
        pytest.skip(f"{engine} engine not available")
    warnings.filterwarnings("ignore")
    got, value, grad, _ = _run(engine, entry["case"], entry["points"], np.asarray(entry["x0"], float))
    reached, conditioning = entry["errors"][engine], entry["conditioning"]
    for quantity, result in zip(QUANTITIES, got):
        truth = _complex(entry["truth"][quantity], result)
        bound = max(10 * reached[quantity], 0 if SAME_PLATFORM else conditioning[quantity], 1e-15)
        assert _rel(result, truth) <= bound, (quantity, _rel(result, truth), bound)
    assert np.isfinite(value)
    loss_error = abs(value - entry["loss"]) / abs(entry["loss"])
    loss_bound = max(
        10 * reached["loss"],
        0 if SAME_PLATFORM else conditioning["sensitivity"] / max(abs(entry["loss"]), 1.0),
        1e-15,
    )
    assert loss_error <= loss_bound, ("loss", loss_error, loss_bound)
    truth_grad = np.asarray(entry["gradient"])
    error = float(np.linalg.norm(grad - truth_grad) / np.linalg.norm(truth_grad))
    bound = max(10 * reached["gradient"], 0 if SAME_PLATFORM else conditioning["gradient"], 1e-15)
    assert error <= bound, ("gradient", error, bound)


LIVE = ["aligo-am@9", "voyager-am@9", "michelson@9", "uifo3-saturated@9"]


def test_jax_compensated_residual_survives_compilation():
    jax = pytest.importorskip("jax")
    from difo._compensated_jax import Pattern

    offset = 2.0**-27
    pattern = Pattern([0, 0, 1, 1], [0, 1, 0, 1], 2)
    values = np.array([1.0 + offset, -1.0, 1j * (1.0 + offset), -1j])
    x = np.array([1.0 - offset, 1.0], dtype=complex)
    # Each row cancels to -(offset ** 2) before the residual negates it.
    # Rounding the large product first would erase that term.
    actual = jax.jit(pattern.residual)(values, np.zeros_like(x), x)
    np.testing.assert_array_equal(actual, offset**2 * np.array([1.0, 1j]))


@pytest.mark.skipif(find_spec("scipy") is None, reason="the live truth solves with SciPy")
@pytest.mark.parametrize("engine", ["numpy", "native"])
@pytest.mark.parametrize("key", LIVE)
def test_host_engine_matches_live_truth(key, engine):
    """The NumPy and native engines against the same systems solved by SciPy's SuperLU
    refined to the correctly rounded solution: for NumPy no conditioning allowance (the
    same assembly, the same platform), for native within 10x its recorded C++/libm error."""
    import accuracy_matrix as M

    if engine == "native" and not _engine_available("native"):
        pytest.skip("native engine not available")
    warnings.filterwarnings("ignore")
    case, points = DATA[key]["case"], DATA[key]["points"]
    arrays, ports, x0 = M.build(case, points)
    truth = M.run_host(arrays, x0, ports, truth=True)
    result = M.run_host(arrays, x0, ports, numpy=engine == "numpy")
    recorded = DATA[key]["errors"][engine]
    for quantity, got, want in zip(QUANTITIES, M.readout(*result[0], ports), M.readout(*truth[0], ports)):
        bound = 1e-14 if engine == "numpy" else max(10 * recorded[quantity], 1e-14)
        assert _rel(got, want) <= bound, (engine, quantity, _rel(got, want), bound)
    assert np.isfinite(result[1])
    loss_bound = 1e-14 if engine == "numpy" else max(10 * recorded["loss"], 1e-14)
    assert abs(result[1] - truth[1]) / abs(truth[1]) <= loss_bound, (engine, result[1], truth[1])
    error = float(np.linalg.norm(result[2] - truth[2]) / np.linalg.norm(truth[2]))
    grad_bound = 1e-13 if engine == "numpy" else max(10 * recorded["gradient"], 1e-13)
    assert error <= grad_bound, (engine, error, grad_bound)
