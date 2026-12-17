"""Gate behavior is independent of wall-clock speed and optional accelerators."""

import numpy as np
import pytest

from tools.harness import accuracy_gate, paired, stats


def test_schedule_and_verdicts():
    calls = stats.interleave_schedule(20)
    assert calls == stats.interleave_schedule(20)
    orders = {"".join(side for i, side in calls if i == block) for block in range(20)}
    assert orders == {"ABBA", "BAAB"}
    times = np.arange(1, 21)
    for scale, verdict in ((0.95, "ACCEPT"), (1, "NO_REGRESSION"), (1.05, "REGRESS")):
        report = stats.paired_abba_compare(times, times * scale)
        assert report["verdict"] == verdict
        assert report["speedup"] == pytest.approx(1 / scale)
    noisy = np.tile([0.8, 1.2], 10)
    assert stats.paired_abba_compare(times, times * noisy)["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_timings_rejected(bad):
    with pytest.raises(ValueError):
        stats.paired_abba_compare([1] * 4, [1, 1, bad, 1])


def test_checked_outputs_include_tiny_noise_and_layout(tmp_path):
    with pytest.raises(AssertionError, match="Non-finite"):
        accuracy_gate.output_digest([1, np.nan])
    with pytest.raises(AssertionError, match="inputs"):
        paired._check({"input": "x"}, {"input": "y"})
    a = dict(input="x", output="a", path=tmp_path / "a.npz")
    b = dict(input="x", output="b", path=tmp_path / "b.npz")
    np.savez(a["path"], np.array([1e-23, 0.0]))
    np.savez(b["path"], np.array([1e-23, 1e-38]))
    paired._check(a, b)
    for changed in ([1.01e-23, 0], [1e-23], [1e-23, np.nan]):
        np.savez(b["path"], np.asarray(changed))
        with pytest.raises(AssertionError):
            paired._check(a, b)
