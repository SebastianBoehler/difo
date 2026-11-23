"""Generate the repository banner (docs/assets/banner.svg, banner.png).

The drawing is the aLIGO setup that ships with the package, laid out from its component graph:
the script walks the setup's edges from the laser through each component's ports, spaces the
optics by the (log-compressed) edge lengths, and draws every beam with a brightness that follows
the circulating carrier power the simulator computes for that edge. The curve under the title is
the quantum-noise-limited sensitivity of the same simulation.

    python scripts/make_banner.py                 # write the SVG from the stored snapshot
    python scripts/make_banner.py --png           # also render banner.png (needs Chrome/Chromium)
    python scripts/make_banner.py --refresh       # re-run the simulation and update the snapshot
    python scripts/make_banner.py --name "newname" --accent "name" --tagline "..." --eyebrow ""

Change NAME and TAGLINE below (or pass --name / --tagline) to rebrand. Rendering needs only the
standard library; --refresh needs the package installed.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

# --------------------------------------------------------------------------------------------
# The three things to edit when the project is renamed.
NAME = "difo"
NAME_ACCENT = "o"  # trailing part of NAME drawn in the accent colour ("" for none)
# Small line above the name; text between * * is highlighted (here: where the name comes from).
EYEBROW = "*DIF*FERENTIABLE INTERFER*O*METER SIMULATOR"
TAGLINE = "Fast, differentiable frequency-domain simulation of laser interferometers."
HIGHLIGHTS = ("jit · grad · vmap", "native C++ kernel", "CPU + GPU", "validated against Finesse 3")
# --------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = Path(__file__).resolve().parent / "data" / "banner_aligo.json"
ASSETS = ROOT / "docs" / "assets"
WIDTH, HEIGHT = 1280, 640  # 2:1, GitHub's social-preview format

SANS = "ui-sans-serif, -apple-system, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

SETUP_NAMES = {"aligo": "aLIGO", "voyager": "LIGO VOYAGER"}
LABELS = {
    "L0": "LASER",
    "prm": "PRM",
    "bs": "BS",
    "itmx": "ITMX",
    "etmx": "ETMX",
    "itmy": "ITMY",
    "etmy": "ETMY",
    "srm": "SRM",
    "sq1": "SQZ",
}


def extract() -> dict:
    """Build aLIGO, run it and keep what the drawing needs: graph, edge powers, sensitivity."""
    import numpy as np

    import differometor_fast as df

    try:
        from differometor_fast import setups
    except ImportError:  # before the setups were vendored
        from differometor import setups

    setup, _ = setups.aligo()
    frequencies = np.logspace(np.log10(5.0), np.log10(5000.0), 160)
    carrier, signal, noise, detectors, *_, ports = df.run(setup, [("f", "frequency")], frequencies)
    carrier, signal, noise = (np.asarray(v) for v in (carrier, signal, noise))

    def power(port: str) -> float:
        # the carrier amplitudes are normalised so that |a|^2 = 2 P
        return float(abs(carrier[ports[port], 0]) ** 2 / 2) if port in ports else 0.0

    nodes = {name: data["component"] for name, data in setup.nodes(data=True)}
    edges = []
    for source, target, data in setup.edges(data=True):
        source_port, target_port = data["source_port"], data["target_port"]
        forward = max(power(f"{source}.{source_port}.out"), power(f"{target}.{target_port}.in"))
        backward = max(power(f"{target}.{target_port}.out"), power(f"{source}.{source_port}.in"))
        edges.append(
            {
                "source": source,
                "target": target,
                "source_port": source_port,
                "target_port": target_port,
                "length_m": float(data["properties"]["length"]),
                "power_w": max(forward, backward),
            }
        )
    sensitivity = noise / np.abs(signal[int(np.asarray(detectors)[0])])
    return {
        "setup": "aligo",
        "package_version": df.__version__,
        "nodes": nodes,
        "edges": edges,
        "detector_target": next(d["target"] for _, d in setup.nodes(data=True) if d["component"] == "detector"),
        "output_power_w": power("srm.right.out"),
        "frequencies_hz": [float(f) for f in frequencies],
        "sensitivity": [float(s) for s in sensitivity],
    }


# ---- layout ---------------------------------------------------------------------------------

RIGHT, UP, DOWN = (1, 0), (0, -1), (0, 1)


def screen_length(length_m: float) -> float:
    return 40 + 44 * math.log10(1 + length_m)


def layout(data: dict, origin: tuple[float, float]) -> tuple[dict, dict]:
    """Positions and beam directions from the graph: start at the laser, follow the ports."""
    nodes = data["nodes"]
    laser = next(name for name, kind in nodes.items() if kind == "laser")
    position, heading = {laser: origin}, {laser: RIGHT}
    pending = list(data["edges"])
    while pending:
        progressed = False
        for edge in list(pending):
            source, target = edge["source"], edge["target"]
            if source in position and target not in position:
                direction = heading[source]
                if nodes[source] == "beamsplitter":
                    direction = {"right": heading[source], "top": UP, "bottom": DOWN}[edge["source_port"]]
                step = screen_length(edge["length_m"])
                position[target] = (
                    position[source][0] + direction[0] * step,
                    position[source][1] + direction[1] * step,
                )
                heading[target] = direction
            elif target in position and source not in position:
                # a source that feeds a placed optic from behind (the squeezer at the dark port)
                direction = heading[target]
                step = screen_length(edge["length_m"])
                position[source] = (
                    position[target][0] + direction[0] * step,
                    position[target][1] + direction[1] * step,
                )
                heading[source] = direction
            elif source not in position:
                continue
            pending.remove(edge)
            progressed = True
        if not progressed:
            break
    return position, heading


# ---- drawing --------------------------------------------------------------------------------


def beam_style(power_w: float) -> tuple[float, float, float]:
    """(core width, glow width, opacity) from the carrier power on a log scale, 1 mW .. 1 MW."""
    t = min(1.0, max(0.0, (math.log10(max(power_w, 1e-12)) + 3) / 9))
    return 1.2 + 4.2 * t, 7 + 24 * t, 0.32 + 0.68 * t


def format_power(power_w: float) -> str:
    for scale, unit in ((1e6, "MW"), (1e3, "kW"), (1, "W"), (1e-3, "mW")):
        if power_w >= scale:
            value = power_w / scale
            return f"{value:.0f} {unit}" if value >= 100 else f"{value:.2g} {unit}"
    return f"{power_w * 1e6:.2g} µW"


def render(
    data: dict,
    name: str = NAME,
    tagline: str = TAGLINE,
    highlights: tuple[str, ...] = HIGHLIGHTS,
    *,
    accent: str = NAME_ACCENT,
    eyebrow: str = EYEBROW,
    rounded: bool = True,
) -> str:
    position, heading = layout(data, origin=(742, 372))
    nodes, edges = data["nodes"], data["edges"]
    out: list[str] = []
    add = out.append

    radius = 22 if rounded else 0
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
        f'role="img" aria-label="{escape(name)}: {escape(tagline)}">'
    )
    add(f"<title>{escape(name)}</title>")
    add(
        """<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#070a17"/><stop offset="0.55" stop-color="#0a1024"/><stop offset="1" stop-color="#101a38"/>
  </linearGradient>
  <radialGradient id="haze" cx="0.5" cy="0.5" r="0.5">
    <stop offset="0" stop-color="#ff3d5a" stop-opacity="0.26"/><stop offset="0.45" stop-color="#ff3d5a" stop-opacity="0.07"/>
    <stop offset="1" stop-color="#ff3d5a" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="fade" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#0a1024" stop-opacity="1"/><stop offset="1" stop-color="#0a1024" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#ff5d6c"/><stop offset="1" stop-color="#ffb35c"/>
  </linearGradient>
  <linearGradient id="curve" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#6ea8ff" stop-opacity="0.15"/><stop offset="0.25" stop-color="#8fbcff" stop-opacity="0.95"/>
    <stop offset="0.8" stop-color="#8fbcff" stop-opacity="0.95"/><stop offset="1" stop-color="#6ea8ff" stop-opacity="0.15"/>
  </linearGradient>
  <linearGradient id="area" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#6ea8ff" stop-opacity="0"/><stop offset="1" stop-color="#6ea8ff" stop-opacity="0.11"/>
  </linearGradient>
  <linearGradient id="glass" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#e8f2ff" stop-opacity="0.95"/><stop offset="1" stop-color="#8fb4ee" stop-opacity="0.75"/>
  </linearGradient>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="7"/></filter>
  <filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2.2"/></filter>
  <pattern id="table" width="32" height="32" patternUnits="userSpaceOnUse">
    <circle cx="16" cy="16" r="1.2" fill="#9db7ff" fill-opacity="0.2"/>
  </pattern>
"""
        f'  <clipPath id="card"><rect width="{WIDTH}" height="{HEIGHT}" rx="{radius}"/></clipPath>\n</defs>'
    )
    add('<g clip-path="url(#card)">')
    add(f'<rect width="{WIDTH}" height="{HEIGHT}" fill="url(#bg)"/>')
    add(f'<rect width="{WIDTH}" height="{HEIGHT}" fill="url(#table)"/>')
    # the optical table fades out under the text
    add(f'<rect width="760" height="{HEIGHT}" fill="url(#fade)"/>')

    bs = next(n for n, kind in nodes.items() if kind == "beamsplitter")
    bx, by = position[bs]
    add(f'<ellipse cx="{bx:.0f}" cy="{by:.0f}" rx="430" ry="330" fill="url(#haze)"/>')

    # ---- beams ----
    glow, core = [], []
    squeezed = []
    for edge in edges:
        (x1, y1), (x2, y2) = position[edge["source"]], position[edge["target"]]
        if nodes[edge["source"]] == "squeezer":
            squeezed.append(edge)
            continue
        width, halo, opacity = beam_style(edge["power_w"])
        line = f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"'
        glow.append(f'<line {line} stroke="#ff2f4e" stroke-width="{halo:.1f}" stroke-opacity="{0.75 * opacity:.2f}"/>')
        core.append(f'<line {line} stroke="#ff5a6e" stroke-width="{width + 2.4:.1f}" stroke-opacity="{opacity:.2f}"/>')
        core.append(
            f'<line {line} stroke="#fff3ea" stroke-width="{max(1.0, width * 0.45):.1f}" stroke-opacity="{opacity:.2f}"/>'
        )

    # the readout: output port -> circulator -> photodiode, squeezed vacuum injected from the side
    target = data["detector_target"]
    tx, ty = position[target]
    dx, dy = heading[target]
    junction = (tx + dx * 46, ty + dy * 46)
    photodiode = (junction[0] + dx * 50, junction[1] + dy * 50)
    squeezer_at = (junction[0] + 86, junction[1])
    width, halo, opacity = beam_style(data["output_power_w"])
    line = f'x1="{tx:.1f}" y1="{ty:.1f}" x2="{photodiode[0]:.1f}" y2="{photodiode[1]:.1f}"'
    glow.append(f'<line {line} stroke="#ff2f4e" stroke-width="{halo:.1f}" stroke-opacity="{0.75 * opacity:.2f}"/>')
    core.append(f'<line {line} stroke="#ff5a6e" stroke-width="{width + 2.0:.1f}" stroke-opacity="{opacity:.2f}"/>')
    core.append(f'<line {line} stroke="#fff3ea" stroke-width="1" stroke-opacity="{opacity:.2f}"/>')

    add(f'<g filter="url(#glow)" stroke-linecap="round">{"".join(glow)}</g>')
    add(f'<g stroke-linecap="round">{"".join(core)}</g>')
    if squeezed:
        sx, sy = squeezer_at
        add(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{junction[0]:.1f}" y2="{junction[1]:.1f}" stroke="#7fd4ff" '
            'stroke-width="5" stroke-opacity="0.35" filter="url(#soft)"/>'
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{junction[0]:.1f}" y2="{junction[1]:.1f}" stroke="#a8e4ff" '
            'stroke-width="1.6" stroke-dasharray="5 5" stroke-linecap="round"/>'
        )

    # ---- optics ----
    label = lambda x, y, text, anchor="middle", fill="#8ea3cc": add(  # noqa: E731
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{MONO}" font-size="12" '
        f'letter-spacing="0.08em" fill="{fill}">{escape(text)}</text>'
    )

    def mirror(x: float, y: float, direction: tuple[int, int], *, big: bool) -> None:
        long, thick = (46, 9) if big else (34, 7)
        w, h = (thick, long) if direction[0] else (long, thick)
        add(
            f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w}" height="{h}" rx="2.5" fill="url(#glass)" '
            'stroke="#f2f7ff" stroke-opacity="0.9" stroke-width="1"/>'
        )

    for name_, kind in nodes.items():
        if name_ not in position:
            continue
        x, y = position[name_]
        direction = heading[name_]
        if kind == "laser":
            add(
                f'<rect x="{x - 58:.1f}" y="{y - 17:.1f}" width="58" height="34" rx="5" fill="#141d3a" stroke="#c9d9ff" '
                'stroke-opacity="0.85" stroke-width="1.2"/>'
                f'<rect x="{x - 6:.1f}" y="{y - 6:.1f}" width="6" height="12" fill="#ff5a6e"/>'
                f'<circle cx="{x - 44:.1f}" cy="{y - 6:.1f}" r="2.2" fill="#ff5a6e"/>'
            )
            label(x - 29, y + 36, LABELS.get(name_, name_))
            emitted = max((e["power_w"] for e in edges if e["source"] == name_), default=0.0)
            if emitted:
                label(x - 29, y - 28, format_power(emitted), fill="#ffc9b8")
        elif kind == "mirror":
            big = name_ in _test_masses(data)
            mirror(x, y, direction, big=big)
            text = LABELS.get(name_, name_.upper())
            if direction[0]:
                label(x, y + (44 if big else 38), text)
            else:
                label(x + 36, y + 4, text, anchor="start")
        elif kind == "beamsplitter":
            add(
                f'<g transform="rotate(-45 {x:.1f} {y:.1f})"><rect x="{x - 5:.1f}" y="{y - 30:.1f}" width="10" height="60" '
                'rx="2.5" fill="url(#glass)" fill-opacity="0.8" stroke="#f2f7ff" stroke-opacity="0.9" stroke-width="1"/></g>'
            )
            label(x - 30, y + 44, LABELS.get(name_, name_.upper()))
    # readout hardware
    jx, jy = junction
    add(
        f'<rect x="{jx - 9:.1f}" y="{jy - 9:.1f}" width="18" height="18" rx="4" fill="#141d3a" stroke="#c9d9ff" '
        'stroke-opacity="0.85" stroke-width="1.2"/>'
        f'<path d="M {jx - 4:.1f} {jy + 1:.1f} a 4 4 0 1 1 4 4" fill="none" stroke="#c9d9ff" stroke-width="1.1"/>'
    )
    px, py = photodiode
    add(
        f'<path d="M {px - 15:.1f} {py:.1f} h 30 a 15 15 0 0 1 -30 0 z" fill="#141d3a" stroke="#c9d9ff" '
        'stroke-opacity="0.9" stroke-width="1.2"/>'
        f'<rect x="{px - 9:.1f}" y="{py - 1.5:.1f}" width="18" height="3" fill="#ff7a88"/>'
    )
    label(px - 26, py + 12, "PD", anchor="end")
    if squeezed:
        sx, sy = squeezer_at
        add(
            f'<rect x="{sx:.1f}" y="{sy - 14:.1f}" width="46" height="28" rx="5" fill="#141d3a" stroke="#a8e4ff" '
            'stroke-opacity="0.9" stroke-width="1.2"/>'
            f'<ellipse cx="{sx + 23:.1f}" cy="{sy:.1f}" rx="12" ry="4.5" fill="none" stroke="#a8e4ff" stroke-width="1.2" '
            f'transform="rotate(-25 {sx + 23:.1f} {sy:.1f})"/>'
        )
        label(sx + 23, sy + 32, LABELS.get(squeezed[0]["source"], "SQZ"), fill="#8fc4e0")

    # ---- power and length annotations, straight from the simulation ----
    by_pair = {(e["source"], e["target"]): e for e in edges}
    for (source, target_), edge in by_pair.items():
        if nodes[source] == "squeezer" or edge["power_w"] < 1:
            continue
        (x1, y1), (x2, y2) = position[source], position[target_]
        if math.hypot(x2 - x1, y2 - y1) < 100:
            continue
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        text = format_power(edge["power_w"])
        if edge["length_m"] >= 1000:
            text += f" · {edge['length_m'] / 1000:.3g} km"
        if y1 == y2:
            label(mx, my - 20, text, fill="#ffc9b8")
        else:
            label(mx + 20, my + 4, text, anchor="start", fill="#ffc9b8")

    # ---- title block ----
    y = 150
    if eyebrow:
        pieces = eyebrow.split("*")
        spans = "".join(
            f'<tspan fill="{"#ff8a7a" if i % 2 else "#6f83ad"}">{escape(piece)}</tspan>'
            for i, piece in enumerate(pieces)
        )
        add(f'<text x="76" y="{y}" font-family="{MONO}" font-size="13" letter-spacing="0.22em">{spans}</text>')
    stem = name[: -len(accent)] if accent and name.endswith(accent) else name
    tail = name[len(stem) :]
    size = 132 if len(name) <= 6 else 88 if len(name) <= 11 else 62
    y += 30 + round(size * 0.74)
    add(
        f'<text x="{72 - size * 0.04:.1f}" y="{y}" font-family="{SANS}" font-size="{size}" font-weight="700" '
        f'letter-spacing="-0.03em" fill="#f5f8ff">{escape(stem)}<tspan fill="url(#accent)">{escape(tail)}</tspan></text>'
    )
    y += 54
    for piece in _wrap(tagline, 40):
        add(
            f'<text x="74" y="{y}" font-family="{SANS}" font-size="25" font-weight="400" fill="#c3cfea">'
            f"{escape(piece)}</text>"
        )
        y += 34
    y += 8
    separator = "  ·  "
    for row in _wrap_items(highlights, separator, 46):
        add(
            f'<text x="74" y="{y}" font-family="{MONO}" font-size="13.5" letter-spacing="0.02em" fill="#8ea3cc" '
            'xml:space="preserve">'
            + f'<tspan fill="#ff7a80">{separator}</tspan>'.join(escape(h) for h in row)
            + "</text>"
        )
        y += 24

    # ---- sensitivity curve (log-log) ----
    f, s = data["frequencies_hz"], data["sensitivity"]
    x0, x1, y0, y1 = 74, 600, 486, 572
    lf = [math.log10(v) for v in f]
    ls = [math.log10(v) for v in s]
    lo, hi = min(ls), max(ls)
    points = [
        (x0 + (a - lf[0]) / (lf[-1] - lf[0]) * (x1 - x0), y1 - (b - lo) / (hi - lo) * (y1 - y0) * 0.94 - 5)
        for a, b in zip(lf, ls)
    ]
    path = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in points)
    add(f'<path d="{path} L {x1} {y1 + 8} L {x0} {y1 + 8} Z" fill="url(#area)"/>')
    add(f'<path d="{path}" fill="none" stroke="url(#curve)" stroke-width="2" stroke-linejoin="round"/>')
    add(f'<line x1="{x0}" y1="{y1 + 8}" x2="{x1}" y2="{y1 + 8}" stroke="#9db7ff" stroke-opacity="0.25"/>')
    for hz, text in ((10, "10 Hz"), (100, "100 Hz"), (1000, "1 kHz")):
        x = x0 + (math.log10(hz) - lf[0]) / (lf[-1] - lf[0]) * (x1 - x0)
        add(f'<line x1="{x:.1f}" y1="{y1 + 8}" x2="{x:.1f}" y2="{y1 + 13}" stroke="#9db7ff" stroke-opacity="0.4"/>')
        add(
            f'<text x="{x:.1f}" y="{y1 + 28}" text-anchor="middle" font-family="{MONO}" font-size="11" fill="#6f83ad">'
            f"{text}</text>"
        )
    add(
        f'<text x="{x1}" y="{y0 + 4}" text-anchor="end" font-family="{MONO}" font-size="11" letter-spacing="0.08em" '
        f'fill="#6f83ad">QUANTUM-NOISE-LIMITED SENSITIVITY · {escape(SETUP_NAMES.get(data["setup"], data["setup"]))}</text>'
    )

    add("</g>")
    add(
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="{radius}" fill="none" stroke="#ffffff" '
        'stroke-opacity="0.09"/>'
    )
    add("</svg>")
    return "\n".join(out) + "\n"


def _test_masses(data: dict) -> set[str]:
    """The mirrors at the ends of the kilometre-scale cavities: drawn larger."""
    return {e[end] for e in data["edges"] if e["length_m"] >= 1000 for end in ("source", "target")}


def _wrap_items(items: tuple[str, ...], separator: str, width: int) -> list[list[str]]:
    rows: list[list[str]] = [[]]
    for item in items:
        if rows[-1] and len(separator.join([*rows[-1], item])) > width:
            rows.append([])
        rows[-1].append(item)
    return rows


def _wrap(text: str, width: int) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return [*lines, current] if current else lines


# ---- PNG ------------------------------------------------------------------------------------

BROWSERS = (
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)


def svg_to_png(
    svg: Path, png: Path, width: int, height: int, *, scale: int = 1, background: str = "transparent"
) -> None:
    """Render with a headless Chromium, i.e. the engine GitHub's visitors see the SVG with."""
    browser = next((b for b in BROWSERS if shutil.which(b) or Path(b).exists()), None)
    if browser is None:
        sys.exit("No Chrome/Chromium found for --png. Open the SVG in a browser, or convert it with any SVG renderer.")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(
            f"<!doctype html><html><body style='margin:0;background:{background}'>"
            f"<img src='{svg.resolve().as_uri()}' width='{width}' height='{height}' style='display:block'></body></html>"
        )
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--default-background-color=00000000",
                f"--force-device-scale-factor={scale}",
                f"--window-size={width},{height}",
                f"--user-data-dir={tmp}/profile",
                f"--screenshot={png.resolve()}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--accent", default=None, help="trailing part of the name drawn in the accent colour")
    parser.add_argument("--tagline", default=TAGLINE)
    parser.add_argument("--eyebrow", default=None, help="small line above the name; *...* is highlighted")
    parser.add_argument("--refresh", action="store_true", help="re-run the simulation and update the stored snapshot")
    parser.add_argument("--png", action="store_true", help="also write banner.png (1280x640, full bleed)")
    parser.add_argument("--out", type=Path, default=ASSETS)
    args = parser.parse_args()

    if args.refresh or not SNAPSHOT.exists():
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(extract(), indent=1) + "\n")
        print(f"wrote {SNAPSHOT.relative_to(ROOT)}")
    data = json.loads(SNAPSHOT.read_text())

    args.out.mkdir(parents=True, exist_ok=True)
    accent = args.accent if args.accent is not None else (NAME_ACCENT if args.name == NAME else "")
    eyebrow = args.eyebrow if args.eyebrow is not None else (EYEBROW if args.name == NAME else "")
    options = {"name": args.name, "tagline": args.tagline, "accent": accent, "eyebrow": eyebrow}
    svg = args.out / "banner.svg"
    svg.write_text(render(data, **options))
    print(f"wrote {svg}")
    if args.png:
        with tempfile.TemporaryDirectory() as tmp:
            square = Path(tmp) / "banner-full.svg"
            square.write_text(render(data, **options, rounded=False))
            png = args.out / "banner.png"
            svg_to_png(square, png, WIDTH, HEIGHT)
            print(f"wrote {png}")


if __name__ == "__main__":
    main()
