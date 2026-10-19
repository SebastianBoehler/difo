"""Record the default configuration's outputs (size-3 UIFO, 50 broadband frequencies,
sensitivity_qamplfreq_noise, default engine) as exact float hex, for the bit-for-bit
regression test ``tests/test_baseline.py``.

    python scripts/record_baseline.py            # writes tests/data/baseline_default.json
    python scripts/record_baseline.py --check    # compare instead of writing
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))
from conftest import points, problem  # noqa: E402

import differometor_fast as dff  # noqa: E402
from differometor_fast import reference as R  # noqa: E402

SEEDS = [1491006541, 2026, 1428616627]
TAGS = ["rand0", "edge0"]
OUT = pathlib.Path(__file__).resolve().parents[1] / "tests" / "data" / "baseline_default.json"


def _hex(a):
    import numpy as np
    return [float(v).hex() for v in np.ravel(np.asarray(a, dtype=float))]


def compute(seeds=SEEDS, tags=TAGS):
    out = {}
    for seed in seeds:
        prob = problem(seed)
        f = R.value_and_grad_x(prob, dff.make_eval_core(prob))
        pts = points(seed, prob)
        for tag in tags:
            (loss, aux), grad = jax.device_get(f(pts[tag]))
            out[f"{seed}:{tag}"] = dict(x=_hex(pts[tag]), loss=_hex(loss), grad=_hex(grad),
                                        violations=_hex(aux["violations"]),
                                        is_feasible=bool(aux["is_feasible"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    got = compute()
    if a.check:
        ref = json.loads(OUT.read_text())["points"]
        bad = [k for k in ref if ref[k] != got[k]]
        print("BIT-EXACT" if not bad else f"DIFFERS: {bad}")
        return 1 if bad else 0
    meta = dict(jax=jax.__version__, backend=jax.default_backend(), machine=platform.machine(),
                system=platform.system(), note="recorded before the verified-configuration registry change")
    OUT.write_text(json.dumps(dict(meta=meta, points=got), indent=0) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
