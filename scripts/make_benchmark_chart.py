"""Generate the benchmark chart (docs/assets/benchmark.svg and benchmark-dark.svg).

    python scripts/make_benchmark_chart.py               # the two SVGs
    python scripts/make_benchmark_chart.py --png DIR     # plus PNG previews (needs Chrome/Chromium)

Every number below was measured; nothing is extrapolated. Sources (docs/benchmarks.md has the
full tables and the method):

* First result: scripts/bench_matrix.py, one fresh process per cell, 100 frequencies unless noted
  (UIFO: 50). Time from process start to the first output of a plain ``simulate`` call: import +
  build + solve. Both columns come from the same run. For the UIFO rows the construction of the
  dfbench problem, which is dfbench's own code in both columns, is not counted.
* Batched throughput: ``jit(vmap(value_and_grad))`` at batch 4 through the public API, one fresh
  process per cell, alternating between two batches of designs. The two columns come from two runs
  of the same matrix on the same machine (the Voyager row was measured in both: 28.3 and 27.3).

All on one Apple M4 Max (14 cores), CPU, Python 3.12, JAX 0.9.0.1, against differometor 0.0.5.
To update the chart, replace the rows and the provenance line of a panel.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from _svg import MONO, THEMES, rect, text, write_pair

NAME = "difo"
BASELINE = "differometor 0.0.5"
HARDWARE = "Apple M4 Max (14 cores), CPU · Python 3.12 · JAX 0.9.0.1 · one fresh process per cell"
FOOTNOTE = "* without the construction of the dfbench problem · tables and method: docs/benchmarks.md"

PANELS = [
    {
        "title": "Time to first result",
        "subtitle": "process start to the first simulate() output · seconds · lower is better",
        "unit": "s",
        "better": "lower",
        "domain": (0.009, 16.0),
        "ticks": [(0.1, "0.1 s"), (1.0, "1 s"), (10.0, "10 s")],
        # setup, differometor 0.0.5, this package
        "rows": [
            ("Voyager", 4.459, 0.0480),
            ("Voyager · frequency mod.", 4.519, 0.0479),
            ("aLIGO", 4.652, 0.0447),
            ("aLIGO · amplitude mod.", 4.754, 0.0441),
            ("aLIGO · 30 frequencies", 4.765, 0.0439),
            ("UIFO 3×3 · 1491006541 *", 5.328, 0.0995),
            ("UIFO 3×3 · 42 *", 6.645, 0.1161),
        ],
    },
    {
        "title": "Batched gradient throughput",
        "subtitle": "jit(vmap(value_and_grad)), batch 4 · designs per second · higher is better",
        "unit": "/s",
        "better": "higher",
        "domain": (0.22, 30000.0),
        "ticks": [(1, "1"), (10, "10"), (100, "100"), (1000, "1k"), (10000, "10k")],
        "rows": [
            ("Voyager · 51 frequencies", 28.3, 1609.8),
            ("Voyager · amplitude mod.", 55.3, 2520.5),
            ("Voyager · frequency mod.", 159.7, 4979.5),
            ("Voyager · tuning sweep", 397.3, 5969.8),
            ("aLIGO · 101 frequencies", 52.2, 1385.8),
            ("aLIGO · amplitude mod.", 183.8, 3891.2),
            ("aLIGO · frequency mod.", 531.8, 7114.3),
            ("UIFO 2×2 · 42", 4.8, 396.8),
            ("UIFO 3×3 · 1491006541", 0.9, 281.8),
        ],
    },
]

W = 1000
ROW = 30
PANEL_W, LABEL_W, RATIO_W = 464, 170, 54


def number(value: float, unit: str) -> str:
    if unit == "s":
        return f"{value:.2f} s" if value < 1 else f"{value:.1f} s"
    return f"{value:,.0f}" if value >= 10 else f"{value:.1f}"


def render(theme: str) -> str:
    c = THEMES[theme]
    ours = c["accent"] if theme == "light" else "#f4566a"
    base = "#7b869f" if theme == "light" else "#8391b6"
    rows = max(len(p["rows"]) for p in PANELS)
    top = 172
    axis_y = top + rows * ROW + 4
    H = axis_y + 84
    out: list[str] = []
    add = out.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Benchmarks of {NAME} against {BASELINE}: time to first result and batched gradient throughput '
        'per setup. The numbers are in the table next to this chart.">'
    )
    add(rect(0, 0, W, H, fill=c["bg"], r=16))
    add(rect(0.5, 0.5, W - 1, H - 1, fill="none", stroke=c["border"], r=16))

    add(text(24, 41, f"{NAME} against {BASELINE}", size=17, fill=c["ink"], weight=650))
    # legend: two series, named here and told apart by position in every row
    lx = 30
    for label, colour in ((BASELINE, base), (NAME, ours)):
        add(f'<circle cx="{lx:.1f}" cy="62.5" r="5" fill="{colour}"/>')
        add(text(lx + 11, 67, label, size=12.5, fill=c["ink2"]))
        lx += 11 + 6.6 * len(label) + 26

    for index, panel in enumerate(PANELS):
        x0 = 24 + index * (PANEL_W + 24)
        px0, px1 = x0 + LABEL_W, x0 + PANEL_W - RATIO_W
        lo, hi = (math.log10(v) for v in panel["domain"])
        scale = lambda v: px0 + (math.log10(v) - lo) / (hi - lo) * (px1 - px0)  # noqa: E731

        add(text(x0, 112, panel["title"], size=14.5, fill=c["ink"], weight=650))
        add(text(x0, 131, panel["subtitle"], size=12, fill=c["muted"]))
        add(
            text(
                x0 + PANEL_W,
                top - 12,
                "SPEED-UP",
                size=10,
                fill=c["muted"],
                anchor="end",
                family=MONO,
                spacing="0.12em",
            )
        )
        for value, label in panel["ticks"]:
            x = scale(value)
            add(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{axis_y}" stroke="{c["grid"]}" stroke-width="1"/>')
            add(text(x, axis_y + 18, label, size=12, fill=c["muted"], anchor="middle"))
        add(f'<line x1="{px0}" y1="{axis_y}" x2="{px1}" y2="{axis_y}" stroke="{c["border"]}" stroke-width="1"/>')

        for i, (setup, theirs, mine) in enumerate(panel["rows"]):
            y = top + i * ROW + ROW / 2
            xa, xb = scale(theirs), scale(mine)
            add(text(x0, y + 4.5, setup, size=13, fill=c["ink2"]))
            add(
                f'<line x1="{xa:.1f}" y1="{y:.1f}" x2="{xb:.1f}" y2="{y:.1f}" stroke="{ours}" stroke-opacity="0.32" '
                'stroke-width="3" stroke-linecap="round"/>'
            )
            for cx, colour in ((xa, base), (xb, ours)):
                add(f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="5.5" fill="{colour}" stroke="{c["bg"]}" stroke-width="2"/>')
            left, right = (xb, xa) if xb < xa else (xa, xb)
            left_value, right_value = (mine, theirs) if xb < xa else (theirs, mine)
            add(text(left - 10, y + 4, number(left_value, panel["unit"]), size=11.5, fill=c["muted"], anchor="end"))
            add(text(right + 10, y + 4, number(right_value, panel["unit"]), size=11.5, fill=c["muted"]))
            ratio = theirs / mine if panel["better"] == "lower" else mine / theirs
            add(text(x0 + PANEL_W, y + 4.5, f"{ratio:,.0f}×", size=14, fill=c["ink"], anchor="end", weight=650))

    add(text(24, H - 39, HARDWARE, size=11.5, fill=c["muted"]))
    add(text(24, H - 20, FOOTNOTE, size=11.5, fill=c["muted"]))
    add("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--png", type=Path, default=None, metavar="DIR", help="also render PNG previews into DIR")
    args = parser.parse_args()
    rows = max(len(p["rows"]) for p in PANELS)
    write_pair("benchmark", render, png_dir=args.png, size=(W, 172 + rows * ROW + 4 + 84))


if __name__ == "__main__":
    main()
