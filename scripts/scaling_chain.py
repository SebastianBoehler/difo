"""Scaling probe on a public, generated family: a chain of N coupled cavities.

Laser -> m0 -> m1 -> ... -> m{N}; the strain-like signal drives the space between the first two
mirrors, a free mass hangs on every mirror, and the readout is the reflection port of m0 (a
small detuning of m1 acts as a DC offset). Sizes grow linearly with N, so the
timing against the number of unknowns shows how each engine scales without using any external
topology. Times are warm medians over distinct designs in one process (difo native value, difo
native value and gradient, and optionally differometor's jitted value and gradient); one process
per tool. Pilot quality: one run, on a shared machine.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def chain(df, n):
    S = df.Setup()
    S.add("laser", "L0", power=10)
    for i in range(n + 1):
        # a small detuning of m1 puts part of the phase signal into the power quadrature (DC readout)
        S.add("mirror", f"m{i}", transmissivity=0.01 if i else 0.03, loss=10e-6, tuning=0.01 if i == 1 else 0)
        S.add("free_mass", f"m{i}sus", mass=10, target=f"m{i}")
    S.space("L0", "m0")
    for i in range(n):
        S.space(f"m{i}", f"m{i + 1}", length=10.0 + i)
    S.add("frequency", "f", frequency=5)
    S.add("signal", "darm", target="m0_m1")
    S.add("qnoised", "noise", target="m0", port="left", direction="out")
    S.add("detector", "detector", target="m0", port="left", direction="out")
    return S


def timed(fn, x, reps):
    """Warm median over distinct designs (the host engine returns a memoised result for a repeated x)."""
    rng = np.random.default_rng(0)
    xs = [x * (1 + 1e-6 * rng.standard_normal(x.size)) for _ in range(reps + 1)]
    fn(xs[0])
    out = []
    for xi in xs[1:]:
        t = time.perf_counter()
        fn(xi)
        out.append(time.perf_counter() - t)
    return float(np.median(out))


def measure(tool, n, points, reps):
    freqs = np.logspace(1, 3.7, points)[None]
    if tool == "differometor":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        import differometor as df
    else:
        import difo as df
    S = chain(df, n)
    pairs = [(f"m{i}", "reflectivity") for i in range(n + 1)] + [(f"m{i}", "tuning") for i in range(n + 1)]
    values = freqs if tool != "differometor" else jnp.asarray(freqs)
    arrays, ports, *_ = df.run_build_step(S, [("f", "frequency")], values, pairs)
    arrays.pop("optimized_parameters", None)
    where = np.asarray(arrays["optimized_value_indices"])
    x0 = np.zeros(int(where.max()) + 1)
    x0[where] = np.asarray(arrays["parameters"])[0, np.asarray(arrays["optimized_parameter_indices"])].real
    ports = np.asarray(ports).ravel()
    row = dict(tool=tool, n=n, points=points, unknowns=int(arrays["carrier_matrix"].shape[0]), params=int(x0.size))
    if tool == "differometor":
        size = arrays["carrier_matrix"].shape[0]
        index = ports % size
        sb = np.concatenate((index, index + size))

        def loss(x):
            c, s, q = df.simulate(x, **arrays)
            d = df.signal_detector(c[index], s[sb])
            return jnp.mean(jnp.log(q.reshape(-1, d.shape[-1])[0] / jnp.abs(d[0])))

        vg = jax.jit(jax.value_and_grad(loss))
        row["value_and_grad_s"] = timed(lambda x: jax.block_until_ready(vg(jnp.asarray(x))), x0, reps)
        row["loss"] = float(vg(jnp.asarray(x0))[0])
        return row
    loss = df.losses.MeanLogSensitivity(ports)
    row["value_s"] = timed(lambda x: df.host.simulate(x, arrays), x0, reps)
    row["value_and_grad_s"] = timed(lambda x: df.value_and_grad(loss, x, arrays), x0, reps)
    row["loss"] = float(df.value_and_grad(loss, x0, arrays)[0])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tool", default="difo", choices=("difo", "differometor"))
    p.add_argument("--sizes", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--points", type=int, default=100)
    p.add_argument("--reps", type=int, default=7)
    args = p.parse_args()
    for n in args.sizes:
        print(json.dumps(measure(args.tool, n, args.points, args.reps)), flush=True)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
