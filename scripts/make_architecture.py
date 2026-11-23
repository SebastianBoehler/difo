"""Generate the architecture diagrams in docs/assets, each in a light and a dark variant:

* architecture.svg: the overview, four boxes in a row, drawn 830 px wide so that its text is
  at least 14 px where GitHub shows it;
* architecture-detailed.svg: the engines, what selects them and the steps they share.

    python scripts/make_architecture.py                  # the four SVGs
    python scripts/make_architecture.py --png DIR        # plus PNG previews (needs Chrome/Chromium)

The text of every box is in the tables below; edit it there when the pipeline changes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _svg import MONO, THEMES, rect, text, write_pair

W, H = 1000, 606

SETUP = (
    "Setup",
    ["optical components", "connected by spaces"],
    ["setups.aligo()", "setups.voyager()", "setups.uifo(3)"],
)
BUILD = ("Build", "run_build_step", ["NumPy, about 10 ms", "turns the graph into", "sparse system arrays"])
ENGINES = [
    # title, badge, lines, is the default
    (
        "Native C++ kernel",
        "default on CPU",
        ["plain call: solved directly, JAX is never imported", "jit · grad · vmap: one threaded callback per pass"],
        True,
    ),
    (
        "JAX engine",
        "GPU · fallback",
        [
            "sparse elimination and LU, compiled by XLA",
            'runs on a GPU with device="gpu"; takes forward-mode,',
            "higher derivatives and whatever the kernel does not cover",
        ],
        False,
    ),
    (
        "NumPy host engine",
        "opt-in",
        ['the kernel\'s algorithm in NumPy, with eager="host"'],
        False,
    ),
]
PIPELINE = [
    "dense carrier solve with refinement  →  optical entries  →",
    "static-pattern sparse LU, factored once  →  signal and noise",
]
OUTPUTS = [("carrier", "field at every port"), ("signal", "transfer functions"), ("noise", "quantum noise")]


# ---- overview ----
OVERVIEW_W, OVERVIEW_H = 830, 212
STAGES = [("Setup", "optical layout"), ("Build", "system matrices"), ("Solve", None), ("Results", "signal and noise")]
ENGINE_CHIPS = ["native C++", "JAX", "GPU"]


def render_overview(theme: str) -> str:
    c = THEMES[theme]
    w, h = OVERVIEW_W, OVERVIEW_H
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        'aria-label="Setup, build, solve with the native C++ kernel, JAX or a GPU, results; gradients flow back.">',
        f"""<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5" fill="none" stroke="{c["muted"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
  <marker id="arrow-accent" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5" fill="none" stroke="{c["accent"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
</defs>""",
        rect(0, 0, w, h, fill=c["bg"], r=14),
        rect(0.5, 0.5, w - 1, h - 1, fill="none", stroke=c["border"], r=14),
    ]
    widths, gap, top, height = [150, 150, 270, 150], 26, 30, 104
    x = (w - sum(widths) - gap * (len(widths) - 1)) / 2
    centres = []
    for (title, caption), width in zip(STAGES, widths):
        out.append(rect(x, top, width, height, fill=c["card"], stroke=c["border"], r=12))
        out.append(text(x + 20, top + 40, title, size=20, weight=650, fill=c["ink"]))
        if caption:
            out.append(text(x + 20, top + 70, caption, size=15, fill=c["ink2"]))
        else:
            cx = x + 20
            for chip in ENGINE_CHIPS:
                chip_w = 8.2 * len(chip) + 22
                out.append(rect(cx, top + 54, chip_w, 30, fill=c["bg"], stroke=c["border"], r=15))
                out.append(
                    text(cx + chip_w / 2, top + 74, chip, size=14.5, fill=c["ink2"], anchor="middle", weight=500)
                )
                cx += chip_w + 8
        if centres:
            out.append(
                f'<path d="M {x - gap + 4:.1f} {top + height / 2} H {x - 5:.1f}" fill="none" stroke="{c["muted"]}" '
                'stroke-width="1.5" stroke-linecap="round" marker-end="url(#arrow)"/>'
            )
        centres.append(x + width / 2)
        x += width + gap
    # one dashed return path: the gradient of a loss on the results, back to the setup's parameters
    low = top + height + 44
    out.append(
        f'<path d="M {centres[-1]:.1f} {top + height + 5} V {low} H {centres[0]:.1f} V {top + height + 7}" fill="none" '
        f'stroke="{c["accent"]}" stroke-width="1.5" stroke-dasharray="5 5" stroke-linejoin="round" '
        'stroke-linecap="round" marker-end="url(#arrow-accent)"/>'
    )
    out.append(rect(w / 2 - 58, low - 14, 116, 28, fill=c["bg"], r=4))
    out.append(text(w / 2, low + 5.5, "gradients", size=15.5, fill=c["ink"], anchor="middle", weight=500))
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---- detailed ----


def render(theme: str) -> str:
    c = THEMES[theme]
    out: list[str] = []
    add = out.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        'aria-label="Architecture: a setup is built with NumPy into system arrays; simulate picks the native C++ '
        "kernel, the JAX engine or the NumPy host engine; outputs are carrier, signal and noise, and gradients "
        'return through the reverse pass.">'
    )
    add(
        f"""<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5" fill="none" stroke="{c["muted"]}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
  <marker id="arrow-accent" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 1 1.5 L 8.5 5 L 1 8.5" fill="none" stroke="{c["accent"]}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
  </marker>
  <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="{c["accent"]}"/><stop offset="1" stop-color="{c["accent2"]}"/>
  </linearGradient>
</defs>"""
    )
    add(rect(0, 0, W, H, fill=c["bg"], r=16))
    add(rect(0.5, 0.5, W - 1, H - 1, fill="none", stroke=c["border"], r=16))

    def stage(x, label, number):
        add(text(x, 44, f"{number}  {label}", size=11.5, fill=c["muted"], family=MONO, spacing="0.14em", weight=600))

    def card(x, y, w, h, *, accent=False, fill=None):
        add(
            rect(
                x,
                y,
                w,
                h,
                fill=fill or c["card"],
                stroke=c["accent"] if accent else c["border"],
                width=1.6 if accent else 1,
            )
        )

    def arrow(points, *, accent=False, dash=None):
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in points)
        colour = c["accent"] if accent else c["muted"]
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        add(
            f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="1.6" stroke-linejoin="round" '
            f'stroke-linecap="round" marker-end="url(#arrow{"-accent" if accent else ""})"{extra}/>'
        )

    top = 62
    heights = [46 + 18 * len(lines) for _, _, lines, _ in ENGINES]
    bottom = top + 44 + sum(heights) + 10 * len(heights) + 30 + 18 * len(PIPELINE)
    mid = (top + bottom) / 2  # the axis the four stages share

    # ---- 1 describe ----
    x, w = 24, 160
    stage(x, "DESCRIBE", "1")
    card(x, mid - 100, w, 200)
    title, lines, examples = SETUP
    add(text(x + 16, mid - 70, title, size=16, weight=650, fill=c["ink"]))
    # a small Michelson glyph
    gx, gy = x + w - 46, mid - 87
    add(
        f'<g stroke="{c["accent"]}" stroke-width="1.6" stroke-linecap="round" fill="none">'
        f'<path d="M {gx} {gy + 14} H {gx + 30} M {gx + 14} {gy + 14} V {gy}"/>'
        f'<path d="M {gx + 14} {gy + 14} V {gy + 24}" stroke-opacity="0.45"/></g>'
        f'<g stroke="{c["ink2"]}" stroke-width="1.8" stroke-linecap="round">'
        f'<path d="M {gx + 10} {gy + 18} L {gx + 18} {gy + 10}"/>'
        f'<path d="M {gx + 31} {gy + 10} V {gy + 18} M {gx + 10} {gy - 1} H {gx + 18}"/></g>'
    )
    for i, line in enumerate(lines):
        add(text(x + 16, mid - 44 + 18 * i, line, size=12.5, fill=c["ink2"]))
    for i, example in enumerate(examples):
        add(text(x + 16, mid + 16 + 19 * i, example, size=11.5, fill=c["muted"], family=MONO))
    add(text(x + 16, mid + 16 + 19 * len(examples), "or your own", size=12, fill=c["muted"]))

    # ---- 2 build ----
    bx, bw = 218, 158
    stage(bx, "BUILD", "2")
    card(bx, mid - 100, bw, 200)
    title, function, lines = BUILD
    add(text(bx + 16, mid - 70, title, size=16, weight=650, fill=c["ink"]))
    add(text(bx + 16, mid - 46, function, size=12, fill=c["accent"], family=MONO, weight=600))
    for i, line in enumerate(lines):
        add(text(bx + 16, mid - 20 + 18 * i, line, size=12.5, fill=c["ink2"]))
    add(text(bx + 16, mid + 68, "physics checked", size=12, fill=c["muted"]))
    add(text(bx + 16, mid + 84, "against Finesse 3", size=12, fill=c["muted"]))
    arrow([(x + w + 4, mid), (bx - 5, mid)])

    # ---- 3 solve ----
    sx, sw = 412, 388
    stage(sx, "SOLVE", "3")
    add(rect(sx, top, sw, bottom - top, fill=c["card"], stroke=c["border"], r=14, opacity=0.55, dash="1 0"))
    add(text(sx + 18, top + 28, "simulate(x, **arrays)", size=13, fill=c["ink"], family=MONO, weight=600))
    add(text(sx + sw - 18, top + 28, "picks an engine per call", size=12, fill=c["muted"], anchor="end"))
    y = top + 44
    for (title, badge, lines, default), h in zip(ENGINES, heights):
        card(sx + 14, y, sw - 28, h, accent=default, fill=c["accent_soft"] if default else None)
        add(text(sx + 30, y + 25, title, size=14.5, weight=650, fill=c["ink"]))
        bw_ = 7.0 * len(badge) + 18
        add(
            rect(
                sx + sw - 28 - bw_,
                y + 10,
                bw_,
                21,
                fill="url(#accent)" if default else "none",
                stroke=None if default else c["border"],
                r=10.5,
            )
        )
        add(
            text(
                sx + sw - 28 - bw_ / 2,
                y + 24.5,
                badge,
                size=11,
                fill="#ffffff" if default else c["muted"],
                anchor="middle",
                family=MONO,
                weight=600,
            )
        )
        for i, line in enumerate(lines):
            add(text(sx + 30, y + 46 + 18 * i, line, size=12.5, fill=c["ink2"]))
        y += h + 10
    # the steps every engine runs
    add(
        text(
            sx + 18, y + 16, "EVERY ENGINE RUNS", size=10.5, fill=c["muted"], family=MONO, spacing="0.14em", weight=600
        )
    )
    for i, line in enumerate(PIPELINE):
        add(text(sx + 18, y + 38 + 18 * i, line, size=12.5, fill=c["ink2"]))
    arrow([(bx + bw + 4, mid), (sx - 5, mid)])

    # ---- 4 results ----
    ox, ow = 836, 140
    stage(ox, "RESULTS", "4")
    oy = mid - 126
    for name, what in OUTPUTS:
        card(ox, oy, ow, 54)
        add(text(ox + 14, oy + 23, name, size=13, weight=600, fill=c["ink"], family=MONO))
        add(text(ox + 14, oy + 41, what, size=12, fill=c["ink2"]))
        oy += 62
    arrow([(sx + sw + 4, mid), (ox - 5, mid)], accent=True)
    # derived quantity
    add(rect(ox, oy + 12, ow, 50, fill="none", stroke=c["border"], r=10, dash="4 3"))
    add(text(ox + 14, oy + 33, "sensitivity", size=13, weight=600, fill=c["ink"]))
    add(text(ox + 14, oy + 51, "noise / |signal|", size=11.5, fill=c["ink2"], family=MONO))
    arrow([(ox + ow / 2, oy - 8 + 2), (ox + ow / 2, oy + 8)])

    # ---- parameters in, gradients back ----
    gy = bottom + 62
    add(rect(bx, gy - 21, bw, 42, fill=c["card"], stroke=c["border"], r=21))
    add(text(bx + bw / 2, gy - 2, "parameters x", size=13, weight=600, fill=c["ink"], anchor="middle"))
    add(text(bx + bw / 2, gy + 13, "the design you optimize", size=10.5, fill=c["muted"], anchor="middle"))
    # x enters simulate
    arrow([(bx + bw + 4, gy), (sx + 40, gy), (sx + 40, bottom + 5)])
    # the gradient of a loss on the results returns to x
    line = gy + 50
    arrow(
        [(ox + ow / 2, oy + 66), (ox + ow / 2, line), (bx + bw / 2, line), (bx + bw / 2, gy + 26)],
        accent=True,
        dash="5 4",
    )
    add(
        text(
            ox + ow / 2 - 16,
            line - 10,
            "gradients: one reverse pass through the same factorisation (adjoint solves, custom VJP)",
            size=12,
            fill=c["ink2"],
            anchor="end",
        )
    )

    add("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--png", type=Path, default=None, metavar="DIR", help="also render PNG previews into DIR")
    args = parser.parse_args()
    write_pair("architecture", render_overview, png_dir=args.png, size=(OVERVIEW_W, OVERVIEW_H))
    write_pair("architecture-detailed", render, png_dir=args.png, size=(W, H))


if __name__ == "__main__":
    main()
