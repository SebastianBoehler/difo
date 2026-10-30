"""Bit-for-bit lock of the default configuration (size-3 UIFO, dfbench's 50-point broadband
grid, sensitivity_qamplfreq_noise, default engine).  The reference values were recorded by
``scripts/record_baseline.py`` before the verified-configuration registry was introduced;
any change to the default path that moves a single bit of loss, gradient or violations
fails here.  Exact floats are platform specific, so the test skips on a different
machine type or JAX version (re-record there with the script, from a known-good commit)."""

import json
import pathlib
import platform
import sys

import jax
import pytest

pytestmark = pytest.mark.slow

DATA = pathlib.Path(__file__).with_name("data") / "baseline_default.json"


def test_default_configuration_bit_exact():
    rec = json.loads(DATA.read_text())
    meta = rec["meta"]
    if (meta["jax"], meta["backend"], meta["machine"], meta["system"]) != (
        jax.__version__,
        jax.default_backend(),
        platform.machine(),
        platform.system(),
    ):
        pytest.skip(f"baseline recorded on {meta}; re-record with scripts/record_baseline.py")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from record_baseline import compute

    got = compute()
    assert got.keys() == rec["points"].keys()
    for key, ref in rec["points"].items():
        assert got[key] == ref, key
