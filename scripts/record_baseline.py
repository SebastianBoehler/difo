"""Record the default configuration's outputs (size-3 UIFO, 50 broadband frequencies,
sensitivity_qamplfreq_noise, default engine) as exact float hex, for the bit-for-bit
regression test ``tests/test_baseline.py``.

    python scripts/record_baseline.py            # writes tests/data/baseline_default.json
    python scripts/record_baseline.py --check    # compare instead of writing
    python scripts/record_baseline.py --legacy --check   # the pre-2026-10-24 default, pinned

``--legacy`` pins the options that were the default before docs/profile-2026-10-24.md
(``level_mode="concat"``, ``share_carrier=False``); tests/data/baseline_legacy.json holds
the bits that default produced, so the old path stays locked bit for bit.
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
DATA = pathlib.Path(__file__).resolve().parents[1] / "tests" / "data"
OUT = DATA / "baseline_default.json"
LEGACY = DATA / "baseline_legacy.json"
LEGACY_OPTIONS = dict(level_mode="concat", share_carrier=False)


def _hex(a):
    import numpy as np
    return [float(v).hex() for v in np.ravel(np.asarray(a, dtype=float))]


def compute(seeds=SEEDS, tags=TAGS, **core_kwargs):
    out = {}
    for seed in seeds:
        prob = problem(seed)
        f = R.value_and_grad_x(prob, dff.make_eval_core(prob, **core_kwargs))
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
    ap.add_argument("--legacy", action="store_true", help="the pinned pre-2026-10-24 default (baseline_legacy.json)")
    a = ap.parse_args()
    out = LEGACY if a.legacy else OUT
    got = compute(**(LEGACY_OPTIONS if a.legacy else {}))
    if a.check:
        ref = json.loads(out.read_text())["points"]
        bad = [k for k in ref if ref[k] != got[k]]
        print("BIT-EXACT" if not bad else f"DIFFERS: {bad}")
        return 1 if bad else 0
    meta = dict(jax=jax.__version__, backend=jax.default_backend(), machine=platform.machine(),
                system=platform.system(), options=LEGACY_OPTIONS if a.legacy else "defaults")
    out.write_text(json.dumps(dict(meta=meta, points=got), indent=0) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
