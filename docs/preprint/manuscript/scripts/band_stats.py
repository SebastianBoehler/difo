"""Summary statistics of the band sweep for the manuscript (writes data/app-band-sweep/stats.json).

    python docs/preprint/manuscript/scripts/band_stats.py

Per variant: simulator calls per tool and their ratio; per band, the fraction of the 64 starts
of each tool that end within 1e-3 of the best value any tool found; the paired difference of
those fractions against difo over the 24 bands with a 95 % bootstrap interval (10,000
resamples of bands, seed 0); and the homodyne-over-DC improvement per band.
"""

import json
import pathlib

import numpy as np

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "app-band-sweep"
TOOLS = ("difo", "differometor", "difo-fd")


def main():
    rng = np.random.default_rng(0)
    out = {}
    for v in ("dc", "bhd"):
        D = {t: json.load(open(DATA / f"{t}_{v}.json")) for t in TOOLS}
        nb = len(D["difo"]["bands"])
        hits = {t: [] for t in TOOLS}
        for i in range(nb):
            g = min(D[t]["bands"][i]["best"] for t in TOOLS)
            for t in TOOLS:
                hits[t].append(float(np.mean([r["f"] <= g + 1e-3 for r in D[t]["bands"][i]["runs"]])))
        paired = {}
        for t in TOOLS[1:]:
            d = np.array(hits[t]) - np.array(hits["difo"])
            boot = [rng.choice(d, nb).mean() for _ in range(10000)]
            paired[t] = dict(
                mean=float(d.mean()),
                ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                bands_difo_higher=int((d < 0).sum()),
                ties=int((d == 0).sum()),
            )
        out[v] = dict(
            calls={t: D[t]["calls"] for t in TOOLS},
            fd_over_adjoint_calls=D["difo-fd"]["calls"] / D["difo"]["calls"],
            bands_all_tools_at_global_best=sum(
                all(D[t]["bands"][i]["best"] <= min(D[s]["bands"][i]["best"] for s in TOOLS) + 1e-3 for t in TOOLS)
                for i in range(nb)
            ),
            hit_fraction_mean={t: float(np.mean(hits[t])) for t in TOOLS},
            hit_fraction_vs_difo=paired,
            max_detuning_deg=max(b["best_x"][1] + 90 for b in D["difo"]["bands"]),
        )
    dc = json.load(open(DATA / "difo_dc.json"))["bands"]
    bh = json.load(open(DATA / "difo_bhd.json"))["bands"]
    out["bhd_over_dc"] = [
        dict(
            band=a["band"],
            delta_ln=a["best"] - b["best"],
            asd_lower=1 - float(np.exp(b["best"] - a["best"])),
            dc_vs_stock_asd_lower=1 - float(np.exp(a["best"] - a["f0"])),
        )
        for a, b in zip(dc, bh)
    ]
    (DATA / "stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("dc", "bhd")}, indent=1))


if __name__ == "__main__":
    main()
