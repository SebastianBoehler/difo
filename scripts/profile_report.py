"""Figures and summary tables for docs/profile-*.md from ``profile_core.py`` / ``bench_startup.py`` rows.

    python scripts/profile_report.py --cpu docs/profile/cpu.json --gpu docs/profile/gpu.json \
        --startup-gpu docs/profile/startup_gpu.json --out docs/profile
"""

from __future__ import annotations

import argparse
import json
import os

PHASES = ("entries", "carrier", "signal", "schur", "factor", "trisolve", "refine", "rhs", "noise", "other")
LABELS = {
    "entries": "component eval",
    "carrier": "carrier LU+refine",
    "signal": "signal assembly",
    "schur": "Schur values",
    "factor": "sparse LU",
    "trisolve": "triangular solves",
    "refine": "refinement mat-vecs",
    "rhs": "Schur rhs/expand",
    "noise": "noise/selection",
    "other": "loss, sens., glue",
}
COLORS = ("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD")


def load(paths):
    rows = []
    for p in paths or []:
        if os.path.exists(p):
            rows += [r for r in json.load(open(p)) if "error" not in r]
    return rows


def pick(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def phase_table(rows, title):
    """Markdown table: share of summed kernel time per phase, plus kernels per call."""
    out = [
        f"| {title} | ms/call | kernels | " + " | ".join(LABELS[p] for p in PHASES) + " |",
        "|---|---:|---:|" + "---:|" * len(PHASES),
    ]
    for r in rows:
        t = r["trace"]
        tot = t["kernel_ms_total"] or 1
        out.append(
            f"| {r['variant']} {r['mode']} b{r['batch']} | {r['call_ms_median']:.1f} | {t['kernels_total']:.0f} | "
            + " | ".join(f"{100 * t['kernel_ms'].get(p, 0) / tot:.0f} %" for p in PHASES)
            + " |"
        )
    return "\n".join(out)


def fig_phases(plt, groups, path):
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.6), squeeze=False)
    for ax, (title, rows) in zip(axes[0], groups):
        names = [f"{r['mode']} b{r['batch']}" for r in rows]
        left = [0.0] * len(rows)
        for p, c in zip(PHASES, COLORS):
            vals = [100 * r["trace"]["kernel_ms"].get(p, 0) / (r["trace"]["kernel_ms_total"] or 1) for r in rows]
            ax.barh(names, vals, left=left, color=c, label=LABELS[p])
            left = [a + b for a, b in zip(left, vals)]
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of kernel time (%)")
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
    axes[0][-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_scaling(plt, series, path, key, ylabel, per_design=False):
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for label, rows, style in series:
        rows = sorted(rows, key=lambda r: r["batch"])
        if rows:
            ys = [r[key] / (r["batch"] if per_design else 1) for r in rows]
            ax.plot([r["batch"] for r in rows], ys, style, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch (designs per call)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_startup(plt, rows, path):
    phases = ("import", "build", "patch", "trace", "lower", "compile")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    names = [r["_label"] for r in rows]
    left = [0.0] * len(rows)
    for p, c in zip(phases, COLORS):
        vals = [r["phases"][p]["wall"] for r in rows]
        ax.barh(names, vals, left=left, color=c, label=p)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xlabel("wall seconds to the first call")
    ax.invert_yaxis()
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_ab(plt, panels, path):
    """Before/after from bench_lean.py rows: ms per call against batch, one line per variant."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 3.6), squeeze=False)
    for ax, (title, rows, labels) in zip(axes[0], panels):
        for (v, mode), label in labels.items():
            sel = sorted((r for r in rows if r["variant"] == v and r["mode"] == mode), key=lambda r: r["batch"])
            if sel:
                ax.plot(
                    [r["batch"] for r in sel],
                    [r["median_ms"] for r in sel],
                    "o-" if "now" in label else "o--",
                    label=label,
                )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("batch (designs per call)")
        ax.set_ylabel("ms per call")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", nargs="*", default=[])
    ap.add_argument("--gpu", nargs="*", default=[])
    ap.add_argument("--startup", nargs="*", default=[], help="label=path:opts:mode:batch:run (bench_startup rows)")
    ap.add_argument("--ab-cpu", nargs="*", default=[], help="bench_lean.py rows (CPU)")
    ap.add_argument("--ab-gpu", nargs="*", default=[], help="bench_lean.py rows (GPU)")
    ap.add_argument("--out", default="docs/profile")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(a.out, exist_ok=True)
    cpu, gpu = load(a.cpu), load(a.gpu)
    std = dict(size=3, nfreq=50)
    groups = []
    nocmd = [r for r in gpu if "enable_command_buffer=" in r.get("xla_flags", "")]  # kernels visible
    for name, rows in (("CPU (M4 Max)", cpu), ("GPU (A100 40 GB), command buffers off", nocmd)):
        sel = [r for r in pick(rows, variant="v1", **std) if r["batch"] in (1, 8, 32)]
        if sel:
            groups.append((name + ", v1", sorted(sel, key=lambda r: (r["mode"], r["batch"]))))
    if groups:
        fig_phases(plt, groups, os.path.join(a.out, "phases.png"))
    for key, ylabel, fname, per in (
        ("call_ms_median", "ms per design", "latency.png", True),
        ("temp_bytes", "XLA temp bytes per call", "memory.png", False),
    ):
        series = []
        gdef = [r for r in gpu if not r.get("xla_flags")]
        for dev, rows, mark in (("CPU", cpu, "o"), ("A100", gdef, "s")):
            for v, ls in (("v1", "-"), ("v1-scatter", ":"), ("differometor", "--")):
                for mode in ("vg", "value"):
                    sel = pick(rows, variant=v, mode=mode, **std)
                    if sel:
                        series.append((f"{dev} {v} {mode}", sel, mark + ls))
        fig_scaling(plt, series, os.path.join(a.out, fname), key, ylabel, per)
    abc, abg = load(a.ab_cpu), load(a.ab_gpu)
    if abc or abg:
        cpu_l = {("concat", m): f"{m} before" for m in ("vg", "value")}  # rows recorded before the cleanup
        cpu_l.update({("scatter+sc", m): f"{m} now" for m in ("vg", "value")})
        gpu_l = {("auto", m): f"{m} before" for m in ("vg", "value")}
        gpu_l.update({("auto+sc", m): f"{m} now" for m in ("vg", "value")})
        gpu_l.update({("scatter+sc", m): f"{m} now + level_mode=scatter" for m in ("vg", "value")})
        fig_ab(
            plt,
            [("CPU (M4 Max), value_and_grad = vg", abc, cpu_l), ("A100, value_and_grad = vg", abg, gpu_l)],
            os.path.join(a.out, "before_after.png"),
        )
    srows = []
    for spec in a.startup:
        label, rest = spec.split("=", 1)
        path, opts, mode, batch, run = rest.split(":")
        for r in json.load(open(path)):
            if (r.get("opts"), r.get("mode"), r.get("batch"), r.get("run")) == (
                opts,
                mode,
                int(batch),
                int(run),
            ) and "phases" in r:
                srows.append(dict(r, _label=label))
                break
    if srows:
        fig_startup(plt, srows, os.path.join(a.out, "startup.png"))
    for name, rows in (("CPU", cpu), ("A100, command buffers off", nocmd)):
        sel = sorted(pick(rows, **std), key=lambda r: (r["variant"], r["mode"], r["batch"]))
        if sel:
            print(phase_table([r for r in sel if r["variant"] != "differometor"], name), "\n")


if __name__ == "__main__":
    main()
