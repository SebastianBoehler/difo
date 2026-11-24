# /// script
# requires-python = ">=3.11"
# dependencies = ["fonttools", "uharfbuzz"]
# ///
"""Generate the repository banner (docs/assets/banner.svg, banner.png).

    uv run scripts/make_banner.py                       # the chosen variant, SVG only
    uv run scripts/make_banner.py --png                 # also banner.png (needs Chrome/Chromium)
    uv run scripts/make_banner.py --variant a           # another composition (a, b or c)
    uv run scripts/make_banner.py --name "newname" --tagline "..."
    python scripts/make_banner.py --refresh             # re-run the simulation, update the snapshot

Change NAME and TAGLINE below (or pass --name / --tagline) to rebrand.

The line art is the aLIGO setup that ships with the package. Its optics are placed by walking
the setup's graph from the laser through each component's ports, spaced by the
(log-compressed) lengths of the spaces; the weight of every beam segment follows the carrier
power the simulator computes for it. The type is Geist (SIL Open Font License,
scripts/data/fonts), set with HarfBuzz and written as outlines, so the banner looks the same
on every machine. Rendering needs fonttools and uharfbuzz (`uv run` installs them from the
header above); --refresh needs the package itself.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path

from _svg import svg_to_png

# --------------------------------------------------------------------------------------------
# The things to edit when the project is renamed.
NAME = "difo"
TAGLINE = "Differentiable interferometer simulation."
VARIANT = "c"  # the composition written to docs/assets: "a", "b" or "c"
# --------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
SNAPSHOT = DATA / "banner_aligo.json"
FONT = DATA / "fonts" / "Geist[wght].ttf"
ASSETS = ROOT / "docs" / "assets"
WIDTH, HEIGHT = 1280, 640  # 2:1, GitHub's social-preview format (banner.png)
BANNER_HEIGHT = 400  # the README banner (banner.svg): a strip, not a hero

BACKGROUND = ("#0c0e13", "#090a0e")  # top-left to bottom-right, nearly flat
INK = "#f3f5f9"  # wordmark and optics
MUTED = "#8d95a6"  # tagline
BEAM = "#ff5d6c"  # the one accent
MARGIN = 104
WORDMARK_WEIGHT = 560


def extract() -> dict:
    """Build aLIGO, run it and keep what the drawing needs: the graph and the edge powers."""
    import numpy as np

    import difo as df

    try:
        from difo import setups
    except ImportError:  # before the setups were vendored
        from differometor import setups

    setup, _ = setups.aligo()
    carrier, *_, ports = df.run(setup, [("f", "frequency")], np.array([100.0]))
    carrier = np.asarray(carrier)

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
    return {
        "setup": "aligo",
        "package_version": df.__version__,
        "nodes": nodes,
        "edges": edges,
        "detector_target": next(d["target"] for _, d in setup.nodes(data=True) if d["component"] == "detector"),
        "output_power_w": power("srm.right.out"),
    }


# ---- type -----------------------------------------------------------------------------------


@dataclass
class Run:
    """A line of type as one outline. x runs from 0 at the pen origin; y = 0 is the baseline."""

    path: str
    left: float  # ink edges, for optical alignment
    right: float
    x_height: float
    ascent: float


class Type:
    def __init__(self, path: Path = FONT):
        try:
            import uharfbuzz as hb
            from fontTools.pens.svgPathPen import SVGPathPen
            from fontTools.pens.transformPen import TransformPen
        except ImportError as error:
            raise SystemExit(f"{error}. Run this script with `uv run scripts/make_banner.py`.") from None
        self._hb, self._path_pen, self._transform_pen = hb, SVGPathPen, TransformPen
        self._face = hb.Face(hb.Blob.from_file_path(str(path)))

    def set(self, text: str, size: float, weight: int, tracking: float = 0.0) -> Run:
        """Shape `text` (kerning on); `tracking` is extra letter-spacing in em."""
        hb = self._hb
        font = hb.Font(self._face)
        font.set_variations({"wght": weight})
        buffer = hb.Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        hb.shape(font, buffer, {"kern": True, "liga": False})
        scale = size / self._face.upem
        x, parts, left, right = 0.0, [], None, 0.0
        for info, position in zip(buffer.glyph_infos, buffer.glyph_positions):
            pen = self._path_pen(None, ntos=lambda value: f"{value:.2f}".rstrip("0").rstrip("."))
            font.draw_glyph_with_pen(
                info.codepoint,
                self._transform_pen(pen, (scale, 0, 0, -scale, x + position.x_offset * scale, 0)),
            )
            if pen.getCommands():
                parts.append(pen.getCommands())
                extents = font.get_glyph_extents(info.codepoint)
                left = x + extents.x_bearing * scale if left is None else left
                right = x + (extents.x_bearing + extents.width) * scale
            x += position.x_advance * scale + tracking * size
        height = lambda letter: font.get_glyph_extents(font.get_nominal_glyph(ord(letter))).y_bearing * scale  # noqa: E731
        return Run(" ".join(parts), left or 0.0, right, height("x"), height("d"))


def place(run: Run, x: float, baseline: float, fill: str, *, align: str = "left", opacity: float = 1.0) -> str:
    """Put the ink (not the pen origin) of a run at x: its left edge, or its centre."""
    shift = x - run.left if align == "left" else x - (run.left + run.right) / 2
    extra = f' fill-opacity="{opacity}"' if opacity < 1 else ""
    return f'<path transform="translate({shift:.2f} {baseline:.2f})" d="{run.path}" fill="{fill}"{extra}/>'


# ---- the interferometer ---------------------------------------------------------------------

RIGHT, UP, DOWN = (1, 0), (0, -1), (0, 1)


def layout(data: dict, base: float, per_decade: float) -> tuple[dict, dict]:
    """Positions and beam directions from the graph, relative to the beamsplitter.

    Start at the laser and follow the ports; a space of length L metres is drawn
    base + per_decade * log10(1 + L) long."""
    nodes = data["nodes"]
    laser = next(name for name, kind in nodes.items() if kind == "laser")
    position, heading = {laser: (0.0, 0.0)}, {laser: RIGHT}
    pending = [edge for edge in data["edges"] if nodes[edge["source"]] != "squeezer"]
    while pending:
        progressed = False
        for edge in list(pending):
            source, target = edge["source"], edge["target"]
            if source not in position or target in position:
                continue
            direction = heading[source]
            if nodes[source] == "beamsplitter":
                direction = {"right": heading[source], "top": UP, "bottom": DOWN}[edge["source_port"]]
            step = base + per_decade * math.log10(1 + edge["length_m"])
            position[target] = (
                position[source][0] + direction[0] * step,
                position[source][1] + direction[1] * step,
            )
            heading[target] = direction
            pending.remove(edge)
            progressed = True
        if not progressed:
            break
    bx, by = position[next(name for name, kind in nodes.items() if kind == "beamsplitter")]
    return {name: (x - bx, y - by) for name, (x, y) in position.items()}, heading


def beam_weight(power_w: float) -> tuple[float, float]:
    """(stroke width, opacity) of a beam from its carrier power, log scale from 1 mW to 1 MW."""
    t = min(1.0, max(0.0, (math.log10(max(power_w, 1e-12)) + 3) / 9))
    return 1.0 + 1.0 * t * t, 0.28 + 0.72 * t


@dataclass
class Mark:
    """How one variant draws the interferometer."""

    origin: tuple[float, float]  # where the beamsplitter sits
    base: float = 40.0
    per_decade: float = 44.0
    tick: float = 22.0  # length of a mirror stroke
    stroke: float = 1.5
    optics_opacity: float = 0.92
    beam_opacity: float = 1.0
    glow: float = 0.3  # opacity of the soft light along the arm cavities; 0 for none
    halo: float = 0.1  # opacity of the soft light at the beamsplitter
    bleed: bool = False  # run the laser, the arms and the output to the edge of the canvas
    readout: float = 46.0  # distance from the last mirror to the photodiode
    height: float = HEIGHT  # of the canvas, for the beams that leave it


def draw_mark(data: dict, mark: Mark) -> str:
    position, heading = layout(data, mark.base, mark.per_decade)
    ox, oy = mark.origin
    at = {name: (ox + x, oy + y) for name, (x, y) in position.items()}
    nodes = data["nodes"]
    out: list[str] = []

    def to_edge(point: tuple[float, float], direction: tuple[int, int]) -> tuple[float, float]:
        x, y = point
        if direction[0]:
            return (WIDTH + 2 if direction[0] > 0 else -2, y)
        return (x, mark.height + 2 if direction[1] > 0 else -2)

    segments = []  # (start, end, power)
    arm_ends = {e["target"] for e in data["edges"] if e["length_m"] >= 1000}
    for edge in data["edges"]:
        source, target = edge["source"], edge["target"]
        if nodes[source] == "squeezer":
            continue
        start, end = at[source], at[target]
        if mark.bleed and nodes[source] == "laser":
            start = to_edge(end, (-heading[target][0], -heading[target][1]))
        if mark.bleed and target in arm_ends:
            end = to_edge(start, heading[target])
        segments.append((start, end, edge["power_w"]))
    # the output port: from the last mirror to the photodiode
    last = data["detector_target"]
    direction = heading[last]
    photodiode = (at[last][0] + direction[0] * mark.readout, at[last][1] + direction[1] * mark.readout)
    segments.append((at[last], photodiode, data["output_power_w"]))

    line = lambda a, b: f'x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}"'  # noqa: E731
    if mark.halo:
        out.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="150" fill="url(#halo)" fill-opacity="{mark.halo}"/>')
    if mark.glow:
        strong = [s for s in segments if s[2] >= 1e5]
        out.append(
            f'<g filter="url(#soft)" stroke="{BEAM}" stroke-width="7" stroke-opacity="{mark.glow}" stroke-linecap="round">'
            + "".join(f"<line {line(a, b)}/>" for a, b, _ in strong)
            + "</g>"
        )
    out.append(f'<g stroke="{BEAM}" stroke-linecap="round">')
    for start, end, power in segments:
        width, opacity = beam_weight(power)
        out.append(
            f'<line {line(start, end)} stroke-width="{width:.2f}" stroke-opacity="{opacity * mark.beam_opacity:.2f}"/>'
        )
    out.append("</g>")

    out.append(
        f'<g stroke="{INK}" stroke-opacity="{mark.optics_opacity}" stroke-width="{mark.stroke}" '
        'stroke-linecap="round" fill="none">'
    )
    for name, kind in nodes.items():
        if name not in at:
            continue
        x, y = at[name]
        dx, dy = heading[name]
        if kind == "mirror":
            if mark.bleed and name in arm_ends:
                continue  # the end mirrors are beyond the frame
            half = mark.tick / 2 * (1.25 if name in arm_ends or _is_arm_input(data, name) else 1.0)
            out.append(
                f'<line x1="{x - dy * half:.1f}" y1="{y - dx * half:.1f}" x2="{x + dy * half:.1f}" y2="{y + dx * half:.1f}"/>'
            )
        elif kind == "beamsplitter":
            half = mark.tick * 0.62  # a beam from the left is reflected upwards: the plate rises to the right
            out.append(f'<line x1="{x - half:.1f}" y1="{y + half:.1f}" x2="{x + half:.1f}" y2="{y - half:.1f}"/>')
        elif kind == "laser" and not mark.bleed:
            w, h = mark.tick * 1.1, mark.tick * 0.56
            out.append(
                f'<rect x="{x - w:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h * 0.28:.1f}"/>'
            )
    px, py = photodiode
    r = mark.tick * 0.27
    out.append(f'<circle cx="{px + direction[0] * r:.1f}" cy="{py + direction[1] * r:.1f}" r="{r:.1f}"/>')
    out.append("</g>")
    return "".join(out)


def _is_arm_input(data: dict, name: str) -> bool:
    return any(e["source"] == name and e["length_m"] >= 1000 for e in data["edges"])


# ---- the three compositions -----------------------------------------------------------------


def variant_a(data: dict, type_: Type, name: str, tagline: str, height: float = HEIGHT) -> str:
    """Centred wordmark; the interferometer is a faint figure behind it, its arms leaving the frame."""
    word = type_.set(name, 168, WORDMARK_WEIGHT, -0.045)
    line = type_.set(tagline, 27, 400, -0.005)
    mark = Mark(
        origin=(304, 484),
        base=34,
        per_decade=36,
        tick=26,
        stroke=1.25,
        optics_opacity=0.4,
        beam_opacity=0.55,
        glow=0.12,
        halo=0.07,
        bleed=True,
        readout=40,
    )
    return (
        draw_mark(data, mark)
        + place(word, WIDTH / 2, 318, INK, align="center")
        + place(line, WIDTH / 2, 382, MUTED, align="center")
    )


def variant_b(data: dict, type_: Type, name: str, tagline: str, height: float = HEIGHT) -> str:
    """Wordmark on the left, the interferometer as a compact mark on the right."""
    word = type_.set(name, 172, WORDMARK_WEIGHT, -0.045)
    line = type_.set(tagline, 28, 400, -0.005)
    mark = Mark(origin=(0, 0), base=42, per_decade=47, tick=24, readout=50)
    # the mark keeps the margin of the type and is centred vertically
    position, _ = layout(data, mark.base, mark.per_decade)
    xs, ys = [x for x, _ in position.values()], [y for _, y in position.values()]
    top, bottom = min(ys), max(ys) + mark.readout + mark.tick * 0.54
    mark.origin = (WIDTH - MARGIN - max(xs), (height - (bottom - top)) / 2 - top)
    # the wordmark's x-height band is centred on the beam, the tagline hangs a line below
    baseline = mark.origin[1] + word.x_height / 2
    return draw_mark(data, mark) + place(word, MARGIN, baseline, INK) + place(line, MARGIN, baseline + 62, MUTED)


def variant_c(data: dict, type_: Type, name: str, tagline: str, height: float = HEIGHT) -> str:
    """The beam is the rule the type sits on; the arms run out of the frame.

    At the full 2:1 size this is the social preview; the shorter README strip scales the
    type and the drawing down so the readout still fits below the beam."""
    k = min(1.0, 0.45 + 0.55 * height / HEIGHT)  # 1 at 640, ~0.79 at 400
    word = type_.set(name, 168 * k, WORDMARK_WEIGHT, -0.045)
    line = type_.set(tagline, 27 * k, 400, -0.005)
    beam_y = 356 if height >= HEIGHT else height * 0.54
    mark = Mark(
        origin=(944, beam_y),
        base=44 * k,
        per_decade=46 * k,
        tick=26 * k,
        bleed=True,
        glow=0.22,
        readout=64 * k,
        height=height,
    )
    return (
        draw_mark(data, mark) + place(word, MARGIN, beam_y - 34 * k, INK) + place(line, MARGIN, beam_y + 54 * k, MUTED)
    )


VARIANTS = {"a": variant_a, "b": variant_b, "c": variant_c}


def render(
    data: dict,
    variant: str = VARIANT,
    name: str = NAME,
    tagline: str = TAGLINE,
    *,
    rounded: bool = True,
    height: float = HEIGHT,
) -> str:
    radius = 20 if rounded else 0
    label = escape(f"{name}: {tagline}")
    body = VARIANTS[variant](data, Type(), name, tagline, height)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" aria-label="{label}">
<title>{label}</title>
<defs>
<linearGradient id="background" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BACKGROUND[0]}"/><stop offset="1" stop-color="{BACKGROUND[1]}"/></linearGradient>
<radialGradient id="halo"><stop offset="0" stop-color="{BEAM}"/><stop offset="1" stop-color="{BEAM}" stop-opacity="0"/></radialGradient>
<filter id="soft" x="-20%" y="-20%" width="140%" height="140%" filterUnits="userSpaceOnUse"><feGaussianBlur stdDeviation="6"/></filter>
<clipPath id="card"><rect width="{WIDTH}" height="{height}" rx="{radius}"/></clipPath>
</defs>
<g clip-path="url(#card)">
<rect width="{WIDTH}" height="{height}" fill="url(#background)"/>
{body}
</g>
<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="{radius}" fill="none" stroke="#ffffff" stroke-opacity="0.08"/>
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--tagline", default=TAGLINE)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=VARIANT)
    parser.add_argument("--refresh", action="store_true", help="re-run the simulation and update the stored snapshot")
    parser.add_argument("--png", action="store_true", help="also write the social-preview PNG (1280x640, full bleed)")
    parser.add_argument(
        "--out", type=Path, default=ASSETS / "banner.svg", help="the SVG to write; the PNG goes next to it"
    )
    args = parser.parse_args()

    if args.refresh or not SNAPSHOT.exists():
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(extract(), indent=1) + "\n")
        print(f"wrote {SNAPSHOT.relative_to(ROOT)}")
    data = json.loads(SNAPSHOT.read_text())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(data, args.variant, args.name, args.tagline, height=BANNER_HEIGHT))
    print(f"wrote {args.out}")
    if args.png:
        with tempfile.TemporaryDirectory() as tmp:
            square = Path(tmp) / "banner-full.svg"
            square.write_text(render(data, args.variant, args.name, args.tagline, rounded=False))
            png = args.out.with_suffix(".png")
            svg_to_png(square, png, WIDTH, HEIGHT)
            print(f"wrote {png}")


if __name__ == "__main__":
    main()
