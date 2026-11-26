"""Dark-port probe on a public setup: solver error as the readout carrier vanishes.

aLIGO's DC readout lives on a small differential detuning of the end mirrors (``etmx`` at
90 - 1.25e-4 deg, ``etmy`` at 1.25e-4 deg in ``setups.aligo()``). Shrinking that offset makes
the carrier at the dark port, and with it the readout signal, a vanishing fraction of the
largest field. For each offset this reports the mean log quantum-noise-limited sensitivity and
its gradient (46 parameters, 100 frequencies, 10 Hz - 5 kHz) from

* differometor 0.0.5 as shipped (plain dense LU, ``jax.grad``),
* the same differometor pipeline with every solve and adjoint solve refined on a double-double
  residual (``scripts/truth.py``), the truth of differometor's model,
* difo's default engine (its own model, which differs from differometor's by < 1e-9 on aLIGO
  strain; the gap to the truth therefore bounds difo's solver error from above),

and the ratio of the dark-port carrier amplitude to the largest carrier amplitude.
Run with differometor, JAX and SciPy installed; one process.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OFFSETS = [1.25e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]


def build(df, offset, values):
    S, pairs = df.setups.aligo()
    for name, tuning in (("etmx", 90 - offset), ("etmy", offset)):
        S.nodes[name]["properties"]["tuning"] = tuning
    arrays, ports, *_ = df.run_build_step(S, [("f", "frequency")], values, pairs)
    arrays.pop("optimized_parameters", None)
    where = np.asarray(arrays["optimized_value_indices"])
    x0 = np.zeros(int(where.max()) + 1)
    x0[where] = np.asarray(arrays["parameters"])[0, np.asarray(arrays["optimized_parameter_indices"])].real
    return arrays, np.asarray(ports).ravel(), x0


def main():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    import importlib

    import differometor  # noqa: F401
    import truth as T

    import difo

    sim = importlib.import_module("differometor.simulate")
    freqs = np.logspace(1, 3.7, 100)[None]
    rows = []
    for offset in OFFSETS:
        arrays, ports, x0 = build(sys.modules["differometor"], offset, jnp.asarray(freqs))
        n = int(np.asarray(arrays["carrier_matrix"]).shape[0])
        idx = jnp.asarray(ports % n)

        def loss(x):
            carrier, signal, noise = sim.simulate(x, **arrays)
            fields = carrier[idx]
            detected = jnp.conj(fields) * signal[idx] + fields * signal[n + idx]
            return jnp.mean(jnp.log(noise.reshape(-1, detected.shape[-1])[0] / jnp.abs(detected[0])))

        carrier = np.asarray(sim.simulate(jnp.asarray(x0), **arrays)[0])
        ratio = float(np.abs(carrier[np.asarray(idx)]).max() / np.abs(carrier).max())
        v, g = (np.asarray(a) for a in jax.value_and_grad(loss)(jnp.asarray(x0)))
        original = sim.solve
        sim.solve = T.truth_solve
        try:
            vt, gt = (np.asarray(a) for a in jax.value_and_grad(loss)(jnp.asarray(x0)))
        finally:
            sim.solve = original
        darrays, dports, dx0 = build(difo, offset, freqs)
        vd, gd = difo.value_and_grad(difo.losses.MeanLogSensitivity(dports), dx0, darrays)
        rel = lambda a, b: float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))  # noqa: E731
        rows.append(
            dict(
                offset_deg=offset,
                darkport_over_max=ratio,
                loss_truth=float(vt),
                differometor_loss_err=abs(float(v) - float(vt)) / abs(float(vt)),
                differometor_grad_err=rel(g, gt),
                difo_loss_gap=abs(float(vd) - float(vt)) / abs(float(vt)),
                difo_grad_gap=rel(gd, gt),
            )
        )
        print(json.dumps(rows[-1]), flush=True)


if __name__ == "__main__":
    main()
