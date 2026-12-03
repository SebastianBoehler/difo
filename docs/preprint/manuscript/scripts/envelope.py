"""Re-evaluate the band-sweep optima on one broad grid (the tunable-detector envelope).

Run with difo-public's interpreter (it imports difo and app_band_sweep from that tree):

    ../difo-public/.venv/bin/python docs/preprint/manuscript/scripts/envelope.py \
        --public ../difo-public --out docs/preprint/data/app-band-sweep/envelope.json

For each variant (dc, bhd) and band, the optimum recorded by the difo run is evaluated at
200 log-spaced frequencies from 20 Hz to 5 kHz, together with stock aLIGO. As a consistency
check the mean log sensitivity over each band's own 100-point grid is recomputed and compared
with the recorded optimum.
"""

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve()
DATA = HERE.parents[2] / "data" / "app-band-sweep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True, help="path to the difo-public tree")
    ap.add_argument("--out", default=str(DATA / "envelope.json"))
    a = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(a.public) / "scripts"))
    import app_band_sweep as abs_

    import difo as df

    grid = np.logspace(np.log10(20), np.log10(5000), 200)
    out = {"grid_hz": grid.tolist(), "variants": {}}
    for variant in ("dc", "bhd"):
        rec = json.load(open(DATA / f"difo_{variant}.json"))
        pairs, _ = abs_.VARIANTS[variant]

        def curve(x, freqs):
            vals = np.asarray(freqs)[None]
            arrays, ports, *_ = df.run_build_step(abs_.aligo_setup(df, variant), [("f", "frequency")], vals, pairs)
            arrays.pop("optimized_parameters", None)
            ports = np.asarray(ports).ravel()
            loss = df.losses.MeanLogSensitivity(ports)
            c, s, n = df.host.simulate(np.asarray(x, float), arrays)
            _, _, _, transfer, spectrum, _ = loss._readout(c, s, n)
            return np.ravel(np.log(spectrum[..., 0, :] / np.abs(transfer)))

        bands = []
        for b in rec["bands"]:
            lo, hi = b["band"]
            own = np.logspace(np.log10(lo), np.log10(hi), rec["points"])
            check = float(np.mean(curve(b["best_x"], own)))
            bands.append(
                dict(
                    band=[lo, hi],
                    best=b["best"],
                    recomputed=check,
                    best_x=b["best_x"],
                    ln_sens=curve(b["best_x"], grid).tolist(),
                )
            )
        stock = curve(rec["bands"][0]["x0"], grid).tolist()
        out["variants"][variant] = dict(pairs=pairs, stock_ln_sens=stock, bands=bands)
        worst = max(abs(x["best"] - x["recomputed"]) for x in bands)
        print(variant, "largest |recorded - recomputed| over bands:", worst)
    pathlib.Path(a.out).write_text(json.dumps(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
