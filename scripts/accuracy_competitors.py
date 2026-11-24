"""Gradient accuracy of differometor 0.0.5 and Finesse 3 next to difo's (``accuracy_matrix.py``).

Runs in an environment with Finesse, differometor and JAX (with this package's ``src`` on
``PYTHONPATH``), at the design and grid of the accuracy matrix, for the mean log sensitivity:

* differometor: ``jax.grad`` through its own pipeline, against the same pipeline with every
  dense solve and its adjoint refined on a double-double residual (``scripts/truth.py``'s
  ``truth_solve``): its solver's error on its own model;
* Finesse: forward differences (relative step 1e-6, as ``compare.py`` times them), against
  difo's truth gradient from the matrix's truth cache (the two models agree entry by entry
  to ~1e-13, far below the finite-difference error).

    python scripts/accuracy_competitors.py --truth TRUTH_DIR --recipes RECIPES --cases ... --points 9
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")


def differometor_gradient_error(case, points):
    import importlib

    import compare_cases as C
    import jax
    import jax.numpy as jnp
    import truth as T
    from differometor import setups

    sim = importlib.import_module("differometor.simulate")
    setup, pairs = C.make(case, setups)
    changing, values = C.sweep(case, points)
    arrays, ports, *_ = sim.run_build_step(setup, changing, jnp.asarray(values), pairs)
    arrays.pop("optimized_parameters", None)
    where = np.asarray(arrays["optimized_value_indices"])
    x0 = np.zeros(int(where.max()) + 1)
    x0[where] = np.asarray(arrays["parameters"])[0, np.asarray(arrays["optimized_parameter_indices"])].real
    ports = np.asarray(ports).ravel()
    n = int(np.asarray(arrays["carrier_matrix"]).shape[0])
    idx = jnp.asarray(ports % n)

    def loss(x):
        carrier, signal, noise = sim.simulate(x, **arrays)
        fields = carrier[idx]
        detected = jnp.conj(fields) * signal[idx] + fields * signal[n + idx]
        transfer = detected[0] - detected[1] if len(ports) == 2 else detected[0]
        return jnp.mean(jnp.log(noise.reshape(-1, detected.shape[-1])[0] / jnp.abs(transfer)))

    g = np.asarray(jax.grad(loss)(jnp.asarray(x0)))
    original = sim.solve
    sim.solve = T.truth_solve
    try:
        gt = np.asarray(jax.grad(loss)(jnp.asarray(x0)))
    finally:
        sim.solve = original
    return float(np.linalg.norm(g - gt) / np.linalg.norm(gt))


def finesse_gradient_error(case, points, recipes, truth_dir):
    import compare_cases as C
    import compare_worker as W

    W.finesse_import()
    R = json.load(open(os.path.join(recipes, f"{case}.json")))
    if not W.printable(R):
        return None
    model = W.from_recipe(R)
    knobs = W.Knobs(model, R)
    if knobs.unmapped:
        return None
    x0, props = np.array(R["x0"]), C.properties(R["pairs"])

    def call(x):
        knobs.apply(x)
        return W.finesse_loss(W.finesse_read(model.run(W.finesse_axis(model, R, points)), R))

    steps = C.designs(x0, props, 1, u=np.ones((1, x0.size)))[0]
    base = call(x0)
    g = np.zeros(x0.size)
    for k in range(x0.size):
        x = x0.copy()
        x[k] = steps[k]
        g[k] = (call(x) - base) / (steps[k] - x0[k])
    z = np.load(os.path.join(truth_dir, f"truth-{case}@{points}.npz"))
    if not np.array_equal(z["x"], x0):
        raise ValueError(f"{case}: the recipe's design is not the matrix's")
    gt = z["grad"]
    return float(np.linalg.norm(g - gt) / np.linalg.norm(gt))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--recipes", required=True)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--points", type=int, default=9)
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-finesse", action="store_true")
    a = ap.parse_args()
    out = {}
    for case in a.cases:
        row = {}
        for name, fn in (
            ("differometor", lambda: differometor_gradient_error(case, a.points)),
            ("finesse", lambda: None if a.skip_finesse else finesse_gradient_error(case, a.points, a.recipes, a.truth)),
        ):
            try:
                row[name] = fn()
            except Exception as exc:  # noqa: BLE001
                row[name] = f"{type(exc).__name__}: {exc}"
        out[case] = row
        print(case, json.dumps(row), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
