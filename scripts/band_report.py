"""Summarise per-band parity runs (``parity.py --grid gravitune:<band> --screen``) into the
band table of ``docs/bands.md`` and a JSON summary.

A band passes when every point of the default engine ("fast") and of the dense fallback
meets the broadband rule against the refined reference (loss <= 1e-12 and grad <= 1e-9
relative, or within 10x the conditioning floor), feasibility is identical, everything is
finite and no topology errored.

    python scripts/band_report.py RESULTS_DIR --out docs/bands_summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parity import TOL_GRAD, TOL_LOSS, _ok  # noqa: E402


def band_summary(rows):
    pts = [r for r in rows if r.get("point") != "ERROR"]
    errors = [r for r in rows if r.get("point") == "ERROR"]
    out = dict(
        n_points=len(pts),
        n_topologies=len({r["seed"] for r in pts}),
        n_designs=sum(r["point"].startswith("design:") for r in pts),
        errors=len(errors),
    )
    for impl in ("fast", "dense"):
        pair = f"{impl}_vs_refin"
        have = [r for r in pts if f"{pair}.loss_rel" in r]
        out[f"{impl}.loss_rel.max"] = max(r[f"{pair}.loss_rel"] for r in have)
        out[f"{impl}.grad_rel.max"] = max(r[f"{pair}.grad_rel"] for r in have)
        out[f"{impl}.feasible_equal"] = all(r[f"{pair}.feasible_equal"] for r in have)
        out[f"{impl}.finite"] = all(r[f"{pair}.finite"] for r in have)
        out[f"{impl}.fails"] = [(r["seed"], r["point"]) for r in have if not _ok(r, pair, 10.0)]
        out[f"{impl}.floor_points"] = sum(
            1 for r in have if r[f"{pair}.loss_rel"] > TOL_LOSS or r[f"{pair}.grad_rel"] > TOL_GRAD
        )
    out["ref.loss_rel.max"] = max(r["ref_vs_refin.loss_rel"] for r in pts)
    out["ref.feasibility_flips"] = sum(not r["ref_vs_refin.feasible_equal"] for r in pts)
    out["floor.loss_rel.max"] = max(r.get("floor.loss_rel", 0.0) for r in pts)
    out["floor.grad_rel.max"] = max(r.get("floor.grad_rel", 0.0) for r in pts)
    scr = {r["seed"]: r for r in pts if "screen.ok" in r}
    out["screen.flagged"] = sorted(s for s, r in scr.items() if not r["screen.ok"])
    out["screen.n"] = len(scr)
    out["screen.max_growth"] = max((r["screen.max_growth"] for r in scr.values()), default=None)
    out["pivot.max_growth"] = max(max(r[f"pivot.{k}"][1] for k in ("q", "ampl", "freq")) for r in pts)
    out["passed"] = bool(
        not errors
        and all(not out[f"{i}.fails"] and out[f"{i}.feasible_equal"] and out[f"{i}.finite"] for i in ("fast", "dense"))
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out", default="docs/bands_summary.json")
    a = ap.parse_args()
    res = {}
    for f in sorted(glob.glob(os.path.join(a.results_dir, "*.jsonl"))):
        rows = list(map(json.loads, open(f)))
        grid = next((r["grid"] for r in rows if "grid" in r), None)
        if grid:
            res[grid] = band_summary(rows)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    hdr = (
        "| grid | topologies / points (designs) | fast loss max | fast grad max | dense loss max | dense grad max "
        "| feasibility | screen flagged | max growth | differometor loss err max | passed |"
    )
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for g, s in res.items():
        print(
            f"| {g} | {s['n_topologies']} / {s['n_points']} ({s['n_designs']}) | {s['fast.loss_rel.max']:.1e} "
            f"| {s['fast.grad_rel.max']:.1e} | {s['dense.loss_rel.max']:.1e} | {s['dense.grad_rel.max']:.1e} "
            f"| {'identical' if s['fast.feasible_equal'] and s['dense.feasible_equal'] else 'FLIP'} "
            f"| {len(s['screen.flagged'])}/{s['screen.n']} | {s['pivot.max_growth']:.1e} "
            f"| {s['ref.loss_rel.max']:.1e} | {'yes' if s['passed'] else 'NO'} |"
        )


if __name__ == "__main__":
    main()
