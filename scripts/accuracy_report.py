"""Markdown tables of ``accuracy_matrix.py`` results: each engine before and after, against
the extended-precision truth, with the problem's conditioning.

    python scripts/accuracy_report.py --after after.json [after1000.json ...] --before before.json [...]
"""

from __future__ import annotations

import argparse
import json

QUANTITIES = ("power", "signal", "noise", "sensitivity", "gradient")
ENGINES = ("native", "numpy", "jax")


def fmt(v):
    if v is None:
        return "—"
    if v == 0:
        return "0"
    return f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def load(paths):
    out = {}
    for path in paths:
        out.update(json.load(open(path)))
    return out


def table(after, before, engine):
    lines = [
        f"| case | f | {' | '.join(QUANTITIES)} |",
        "|---|---:|" + "---:|" * len(QUANTITIES),
    ]
    for key, entry in after.items():
        row = entry.get(engine, {})
        if "skipped" in row or "error" in row or not row:
            continue
        old = before.get(key, {}).get(engine, {})
        cells = []
        for q in QUANTITIES:
            new = fmt(row.get(q))
            cells.append(f"{fmt(old.get(q))} → {new}" if old and q in old else new)
        lines.append(f"| {entry['case']} | {entry['points']} | {' | '.join(cells)} |")
    return "\n".join(lines)


def conditioning(after):
    lines = [f"| case | f | {' | '.join(QUANTITIES)} |", "|---|---:|" + "---:|" * len(QUANTITIES)]
    for entry in after.values():
        c = entry.get("conditioning")
        if c:
            lines.append(f"| {entry['case']} | {entry['points']} | {' | '.join(fmt(c[q]) for q in QUANTITIES)} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", nargs="+", required=True)
    ap.add_argument("--before", nargs="*", default=[])
    a = ap.parse_args()
    after, before = load(a.after), load(a.before)
    for engine in ENGINES:
        print(f"\n### {engine}\n\n{table(after, before, engine)}")
    print(f"\n### conditioning (1-ulp input perturbation)\n\n{conditioning(after)}")


if __name__ == "__main__":
    main()
