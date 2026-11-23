"""This package and Finesse 3 on the same setups (``scripts/finesse_suite.py``).

Skipped without Finesse (``pip install finesse``; it is not a dependency).  Each case checks

* the operator level: every entry of the carrier matrix, the signal matrix and the
  quantum-noise source matrix equals Finesse's, and no entry exists on one side only;
* the outputs: powers, demodulated signals, quantum noise and sensitivity against Finesse's
  own matrices solved in extended precision.
"""

import copy
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("finesse")

import differometor_fast as dff  # noqa: E402
from differometor_fast import finesse_reference as FR  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import finesse_suite  # noqa: E402

CASES = finesse_suite.cases()
FAST = [n for n in CASES if n.startswith(("fabry", "michelson", "recycled", "probe-refractive", "probe-open"))]
SLOW = [n for n in CASES if n not in FAST]


def _run(name, points=4):
    builder, spec = CASES[name]
    frequencies = finesse_suite.grid(spec)
    frequencies = np.geomspace(frequencies[0], frequencies[-1], points)
    setup = builder()
    ref = FR.reference(setup, frequencies, matrices=True)
    out = dict(ref=ref)
    for mode in ("differometor", "ours"):
        if mode == "ours":
            package = None
            arrays, detectors, *_ = dff.run_build_step(copy.deepcopy(setup), [("f", "frequency")], frequencies)
        else:  # the differometor package: its builder, its component functions, its solver
            package = "differometor"
            build = importlib.import_module("differometor.simulate").run_build_step
            arrays, detectors, *_ = build(copy.deepcopy(setup), [("f", "frequency")], frequencies[None])
        out[mode] = dict(
            operator=FR.operator_deviations(FR.assemble(arrays, package=package), ref),
            ours=FR.deviations(
                FR.evaluate(setup, frequencies, arrays=(arrays, detectors), package=package), ref["exact"]
            ),
        )
    return out


def _check(name):
    out = _run(name)
    ref, corrected = out["ref"], out["ours"]
    assert ref["outside"] == 0  # every Finesse coupling is between unknowns differometor has
    assert ref["noise_matrix_check"] < 1e-9  # w^H N w on Finesse's matrices is Finesse's qnoised
    for key in ("carrier_matrix", "signal_matrix", "noise_matrix"):
        relative, one_sided, _ = corrected["operator"][key]
        assert one_sided == 0, key
        # a signal coupling carries Finesse's float64 carrier field
        assert relative < (1e-9 if key == "signal_matrix" else 1e-13), key
    ours = corrected["ours"]
    assert ours["carrier"] < 1e-10 and ours["detector_power"] < 1e-10
    assert ours["noise"] < 1e-9
    if "voyager/laser-frequency" not in name:  # vanishes by symmetry: rounding in every code
        assert ours["detector_signal"] < (2e-6 if "laser" in name else 1e-9)
    return out


@pytest.mark.parametrize("name", FAST)
def test_model_is_finesse(name):
    _check(name)


@pytest.mark.slow
@pytest.mark.parametrize("name", SLOW)
def test_model_is_finesse_large(name):
    _check(name)


def test_differences_from_differometor_are_the_documented_ones():
    """The differometor package against Finesse, entry by entry: the sideband frequency (1e-10
    on an entry), the open-port vacuum (entries missing), the beamsplitter's back surface
    (O(1))."""
    plain = _run("michelson/strain")["differometor"]["operator"]
    assert plain["carrier_matrix"][0] < 1e-13 and plain["noise_matrix"][:2] == (0.0, 0)
    assert 1e-12 < plain["signal_matrix"][0] < 1e-9 and plain["signal_matrix"][1] == 0

    port = _run("probe-open-nothing/strain")["differometor"]
    assert port["operator"]["noise_matrix"][1] == 2 * 4  # one port, two sidebands, four frequencies
    assert 0.3 < port["ours"]["noise"] < 0.7

    back = _run("probe-refractive/strain")["differometor"]
    assert back["operator"]["carrier_matrix"][0] > 0.1
    assert back["ours"]["detector_power"] > 1e-2


def test_translation_round_trip_conventions():
    """Every differometor unknown has a Finesse node, and Finesse's printed detector outputs
    equal the extended-precision evaluation of its matrices where the problem is well
    conditioned."""
    setup = finesse_suite.fabry_perot()
    ref = FR.reference(setup, [10.0, 1000.0])
    translation = ref["translation"]
    assert all(unknown is not None for unknown in translation.unknowns())
    assert translation.index_to_node[0] == "l0.p1.i" and translation.block_nodes[0] == "m1.mech.F_z"
    printed = FR.deviations(ref, ref["exact"])
    assert max(printed.values()) < 1e-10
