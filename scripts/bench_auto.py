#!/usr/bin/env python3
"""Compare automatic and explicit device placement with the public NumPy batch API."""

import argparse
import io
import json
import time
from contextlib import redirect_stdout
from statistics import median

import numpy as np

import difo

SETUPS = ("aligo", "voyager", "uifo")
BATCHES = (1, 32, 128, 1024, 4096)


def build(name, points):
    if name == "uifo":
        setup, pairs, *_ = difo.setups.uifo(size=3, random=True, random_seed=2)
    else:
        setup, pairs = getattr(difo.setups, name)("space_modulation")
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], np.geomspace(20, 5000, points), pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    return x, arrays


def quiet_info():
    with redirect_stdout(io.StringIO()):
        return difo.info()


def measure(modes, function, repeats):
    observations, outputs = {}, {}
    for mode in modes:
        difo.configure(device=mode)
        start = time.perf_counter()
        outputs[mode] = function()
        observations[mode] = {"first_s": time.perf_counter() - start, **quiet_info()["last_call"]}
    samples = {mode: [] for mode in modes}
    for cycle in range(repeats):
        for mode in modes[:: (-1 if cycle % 2 else 1)]:
            difo.configure(device=mode)
            start = time.perf_counter()
            outputs[mode] = function()
            samples[mode].append(time.perf_counter() - start)
    for mode in modes:
        observations[mode]["warm_s"] = median(samples[mode])
        observations[mode]["samples_s"] = samples[mode]
    return observations, outputs


def relative(actual, reference):
    return float(np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), 1e-30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--setups", nargs="+", choices=SETUPS, default=SETUPS)
    parser.add_argument("--points", nargs="+", type=int, default=(100, 1000))
    parser.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.gpu:
        difo.configure(device="gpu")
    print(json.dumps({"hardware": quiet_info()}), flush=True)
    for name in args.setups:
        for points in args.points:
            difo.configure(device="auto")
            x, arrays = build(name, points)
            for batch in args.batches:
                rng = np.random.default_rng(54)
                designs = x * (1 - rng.uniform(0, 1e-7, (batch, x.size)))
                function = lambda: difo.value_and_grad(difo.losses.mean_log_noise, designs, arrays)
                modes = ["cpu", "gpu", "auto"] if args.gpu else ["cpu", "auto"]
                observations, outputs = measure(modes, function, args.repeats)
                best = min(modes[:-1], key=lambda mode: observations[mode]["warm_s"])
                errors = {mode: [relative(v, r) for v, r in zip(outputs[mode], outputs["cpu"])] for mode in modes}
                print(
                    json.dumps(
                        {
                            "setup": name,
                            "points": points,
                            "batch": batch,
                            "best": best,
                            "ratio": observations["auto"]["warm_s"] / observations[best]["warm_s"],
                            "relative_errors": errors,
                            "observations": observations,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
