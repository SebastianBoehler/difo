"""Shared pieces of the figure scripts (make_banner, make_architecture, make_benchmark_chart)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"

# System font stacks: an SVG shown through <img> (as on GitHub) cannot load web fonts.
SANS = "ui-sans-serif, -apple-system, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

# One palette per GitHub theme. The dark surface is the banner's.
THEMES = {
    "light": {
        "bg": "#f6f8fb",
        "card": "#ffffff",
        "border": "#d3d9e6",
        "ink": "#121829",
        "ink2": "#465170",
        "muted": "#6b7796",
        "grid": "#e3e7f0",
        "accent": "#d92d4b",
        "accent_soft": "#fdeef0",
        "accent2": "#e8891f",
    },
    "dark": {
        "bg": "#0a1024",
        "card": "#111a36",
        "border": "#2a365e",
        "ink": "#f1f4ff",
        "ink2": "#bcc7e4",
        "muted": "#8391b6",
        "grid": "#1e294b",
        "accent": "#ff5d6c",
        "accent_soft": "#2b1630",
        "accent2": "#ffb35c",
    },
}


def text(x, y, content, *, size=13, fill, weight=400, anchor="start", family=SANS, spacing=None, raw=False) -> str:
    extra = f' letter-spacing="{spacing}"' if spacing else ""
    body = content if raw else escape(content)
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{anchor}" fill="{fill}"{extra}>{body}</text>'
    )


def rect(x, y, w, h, *, fill, stroke=None, r=10, width=1, dash=None, opacity=None) -> str:
    extra = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ""
    extra += f' stroke-dasharray="{dash}"' if dash else ""
    extra += f' fill-opacity="{opacity}"' if opacity is not None else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}"{extra}/>'


def write_pair(name: str, render, *, png_dir: Path | None = None, size: tuple[int, int]) -> None:
    """Write docs/assets/<name>.svg (light) and <name>-dark.svg; optionally PNG previews."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        svg = ASSETS / (f"{name}.svg" if theme == "light" else f"{name}-{theme}.svg")
        svg.write_text(render(theme))
        print(f"wrote {svg.relative_to(ROOT)}")
        if png_dir is not None:
            png_dir.mkdir(parents=True, exist_ok=True)
            png = png_dir / (svg.stem + ".png")
            page = "#ffffff" if theme == "light" else "#0d1117"  # GitHub's page colours
            svg_to_png(svg, png, *size, scale=2, background=page)
            print(f"wrote {png}")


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
