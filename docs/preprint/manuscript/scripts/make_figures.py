"""Figures of the difo preprint, from the raw files in docs/preprint/data only.

    python docs/preprint/manuscript/scripts/make_figures.py [--pubstyle PATH]

The shared figure style (pubstyle.py of the project's publication kit) is loaded from
--pubstyle or the PUBSTYLE_DIR environment variable, so all outputs of the project share one look. Writes PDFs to docs/preprint/manuscript/figures/.
"""

import argparse
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve()
DATA = HERE.parents[2] / "data"
FIG = HERE.parents[1] / "figures"
GPU_DIR = next(DATA.glob("gpu-a100-*[0-9]"))  # raw A100 benchmark (directory name holds the run id)
WIDTH = 6.3  # inches, close to the elsarticle preprint text width


def jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def fig_darkport(ps, plt):
    rows = jsonl(DATA / "darkport_probe_aligo_finesse.jsonl")
    rows.sort(key=lambda r: -r["darkport_over_max"])
    r = np.array([x["darkport_over_max"] for x in rows])
    get = lambda k: np.array([x[k] for x in rows])  # noqa: E731
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharex=True)
    for a, kind in zip(ax, ("loss", "grad")):
        a.loglog(r, get(f"differometor_{kind}_err"), "o-", color=ps.BLUE, ms=3, label="differometor 0.0.5 (dense LU)")
        if kind == "loss":
            a.loglog(r, np.maximum(get("finesse_loss_err"), 1e-17), "s-", color=ps.G2, ms=3,
                     label="Finesse 3.0.3 (KLU)")
        a.loglog(r, get(f"difo_{kind}_gap"), "o-", color=ps.ACC, ms=3, label="difo")
        guide = 1e-17 / r if kind == "loss" else 2e-14 / r
        a.loglog(r, guide, ":", color=ps.G3, lw=1)
        a.text(3e-12, (1e-17 if kind == "loss" else 2e-14) / 3e-12 * 2.5, r"$\propto 1/r$", color=ps.G2, fontsize=7)
        a.set_xlabel(r"dark-port ratio $r$ (dark-port / largest carrier amplitude)")
        a.invert_xaxis()
        a.set_ylim(1e-17 if kind == "loss" else 1e-11, 3)
    ax[0].set_ylabel("relative error of the loss")
    ax[1].set_ylabel("relative error of the gradient")
    for a in ax:
        a.axvline(2e-10, color=ps.G4, lw=0.8, zorder=0)
    ax[0].text(1.5e-10, 1e-16, "one end mirror\noffset only (left)", fontsize=6, color=ps.G2, ha="left")
    ax[0].legend(loc="upper right", fontsize=6.5)
    ax[0].set_title("(a) mean log sensitivity", loc="left")
    ax[1].set_title("(b) gradient (normwise)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "darkport.pdf")


def fig_chain(ps, plt):
    difo = {x["n"]: x for x in jsonl(DATA / "scaling_chain_difo.jsonl")}
    dfm = {x["n"]: x for x in jsonl(DATA / "scaling_chain_differometor.jsonl")}
    fin = {x["n"]: x for x in jsonl(DATA / "scaling_chain_finesse_loaded.jsonl")}
    ns = sorted(difo)
    unk = np.array([difo[n]["unknowns"] for n in ns])
    fig, ax = plt.subplots(figsize=(WIDTH * 0.55, 2.6))
    ax.loglog(unk, [fin[n]["fd_value_and_grad_s_projected"] for n in ns], "s--", color=ps.G2, ms=3,
              label="Finesse 3.0.3, forward differences (projected)")
    ax.loglog(unk, [dfm[n]["value_and_grad_s"] for n in ns], "o-", color=ps.BLUE, ms=3,
              label="differometor 0.0.5, jit(value_and_grad)")
    ax.loglog(unk, [fin[n]["value_s"] for n in ns], "s:", color=ps.G3, ms=3, label="Finesse 3.0.3, one evaluation")
    ax.loglog(unk, [difo[n]["value_and_grad_s"] for n in ns], "o-", color=ps.ACC, ms=3, label="difo, value and gradient")
    ax.set_xlabel("unknowns of the carrier system (chain of N cavities)")
    ax.set_ylabel("wall time per call (s)")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "chain.pdf")


def fig_gpu(ps, plt):
    setups = [("aligo", "aLIGO"), ("voyager", "Voyager"), ("uifo:3:147374465@50", "UIFO 3x3, 50 f")]
    batches = [8, 32, 128]
    rows = {b: json.load(open(GPU_DIR / f"b{b}.json")) for b in batches}
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
    for a, (key, title) in zip(ax, setups):
        for tool, color in (("differometor", ps.BLUE), ("difo", ps.ACC)):
            ys, xs, oom = [], [], []
            for b in batches:
                r = next(x for x in rows[b] if x["variant"] == tool and x["setup"] == key and x["workload"] == "vmap")
                if r.get("designs_per_s"):
                    xs.append(b)
                    ys.append(r["designs_per_s"])
                else:
                    oom.append(b)
            a.loglog(xs, ys, "o-", color=color, ms=3, label="difo" if tool == "difo" else "differometor 0.0.5")
            for b in oom:
                a.plot([b], [3], "x", color=color, ms=6, mew=1.5)
        a.set_xscale("log", base=2)
        a.set_xticks(batches, [str(b) for b in batches])
        a.set_title(title, loc="left")
        a.set_xlabel("batch size")
        a.set_ylim(2, 4000)
    ax[0].set_ylabel("designs per second\n(jit(vmap(value_and_grad)))")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[2].text(32, 4.2, "x: failed (device memory)", color=ps.BLUE, fontsize=7, ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "gpu.pdf")


def fig_envelope(ps, plt):
    env = json.load(open(DATA / "app-band-sweep" / "envelope.json"))
    f = np.array(env["grid_hz"])
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    stock = np.exp(env["variants"]["dc"]["stock_ln_sens"])
    ax[0].loglog(f, stock, color=ps.G2, lw=1.2, label="stock aLIGO")
    for variant, color, label in (("dc", ps.BLUE, "envelope, DC readout"), ("bhd", ps.ACC, "envelope, homodyne (LO phase free)")):
        curves = np.exp(np.array([b["ln_sens"] for b in env["variants"][variant]["bands"]]))
        if variant == "bhd":
            for b, c in list(zip(env["variants"][variant]["bands"], curves))[::4]:
                keep = (f > b["band"][0] / 2) & (f < b["band"][1] * 2)
                ax[0].loglog(f[keep], c[keep], color=ps.ACC_LIGHT, lw=0.6)
        ax[0].loglog(f, curves.min(axis=0), color=color, lw=1.4, label=label)
    ax[0].set_xlabel("frequency (Hz)")
    ax[0].set_ylabel(r"quantum-noise-limited sensitivity (1/$\sqrt{\mathrm{Hz}}$)")
    ax[0].set_xlim(20, 5000)
    ax[0].set_ylim(8e-25, 3e-22)
    ax[0].legend(fontsize=6.5, loc="upper right")
    ax[0].set_title("(a) optimum per octave band and envelope", loc="left")
    for variant, color, label in (("dc", ps.BLUE, "DC readout"), ("bhd", ps.ACC, "homodyne")):
        bands = env["variants"][variant]["bands"]
        centre = [np.sqrt(b["band"][0] * b["band"][1]) for b in bands]
        detune = [b["best_x"][1] + 90.0 for b in bands]
        ax[1].semilogx(centre, detune, "o-", color=color, ms=3, label=label)
    ax[1].axhline(0, color=ps.G3, lw=0.6)
    ax[1].set_xlabel("band centre (Hz)")
    ax[1].set_ylabel("SRM detuning from tuned RSE (deg)")
    ax[1].legend(fontsize=7)
    ax[1].set_title("(b) selected signal-recycling detuning", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "envelope.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubstyle", default=os.environ.get("PUBSTYLE_DIR"), required="PUBSTYLE_DIR" not in os.environ)
    a = ap.parse_args()
    sys.path.insert(0, a.pubstyle)
    import pubstyle as ps

    ps.use(base_pt=8)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(exist_ok=True)
    for make in (fig_darkport, fig_chain, fig_gpu, fig_envelope):
        make(ps, plt)
        print("wrote", make.__name__)


if __name__ == "__main__":
    main()
