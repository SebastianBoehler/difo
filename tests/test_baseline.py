"""Bit-for-bit lock of the default configuration (size-3 UIFO, dfbench's 50-point broadband
grid, sensitivity_qamplfreq_noise, default engine).  The reference values were recorded by
``scripts/record_baseline.py`` before the verified-configuration registry was introduced;
any change to the default path that moves a single bit of loss, gradient or violations
fails here.  ``baseline_legacy.json`` locks the pre-2026-10-24 default (concat level form,
one carrier solve per setup) through explicit options.  Exact floats are platform specific, so the test skips on a different
machine type or JAX version (re-record there with the script, from a known-good commit)."""

import json
import pathlib
import platform
import sys

import jax
import pytest

pytestmark = pytest.mark.slow

DATA = pathlib.Path(__file__).with_name("data")
LEGACY_OPTIONS = dict(level_mode="concat", share_carrier=False)  # the default before 2026-10-24


@pytest.mark.parametrize("name,options", [("baseline_default.json", {}), ("baseline_legacy.json", LEGACY_OPTIONS)])
def test_default_configuration_bit_exact(name, options):
    rec = json.loads((DATA / name).read_text())
    meta = rec["meta"]
    if (meta["jax"], meta["backend"], meta["machine"], meta["system"]) != (
            jax.__version__, jax.default_backend(), platform.machine(), platform.system()):
        pytest.skip(f"baseline recorded on {meta}; re-record with scripts/record_baseline.py")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from record_baseline import compute
    got = compute(**options)
    assert got.keys() == rec["points"].keys()
    for key, ref in rec["points"].items():
        assert got[key] == ref, key
