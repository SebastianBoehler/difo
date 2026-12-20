"""Time CPU and Metal Adam steps at identical inputs, checking every design."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax

import difo

from .bench_precise import errors, strict_misses
from .trajectory import BATCH, RATE, STEPS, prepare


def benchmark(seed):
    reference, solver, z, state, bounded, advance = prepare(seed)

    def step(evaluate):
        start = perf_counter()
        result = evaluate(bounded(z))
        updated = advance(z, state, result[1])
        jax.block_until_ready((result, updated))
        return result, updated, perf_counter() - start

    methods = (reference, solver.value_and_grad_aux)
    for evaluate in methods:
        step(evaluate)
    samples = []
    for i in range(STEPS):
        # Both solvers see the same inputs. Carry only the Metal update forward.
        order = (i % 2, 1 - i % 2)
        results = {k: step(methods[k]) for k in order}
        cpu, metal = results[0], results[1]
        z, state = metal[1]
        err = errors(jax.device_get(metal[0]), jax.device_get(cpu[0]))
        samples.append(
            [
                cpu[2],
                metal[2],
                float(err["grad_rel"].max()),
                float(err["loss_abs"].max()),
                int(err["feasibility_mismatch"].sum()),
                len(strict_misses(err)),
                float(err["loss_rel"].max()),
            ]
        )
    return dict(
        topology=seed,
        batch=BATCH,
        steps=STEPS,
        learning_rate=RATE,
        protocol="One warmup each. Alternate first solver on shared logits and Adam state. Carry Metal updates forward. Check accuracy outside the timer.",
        columns=[
            "native_seconds",
            "current_seconds",
            "max_grad_rel",
            "max_loss_abs",
            "feasibility_mismatches",
            "strict_misses",
            "max_loss_rel",
        ],
        samples=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    difo.configure(profile="cold-fused", device="cpu")
    runs = []
    for seed in (1491006541, 42, 2140138500):
        runs.append(benchmark(seed))
        args.out.write_text(json.dumps(runs, allow_nan=False) + "\n")
        times = runs[-1]["samples"]
        print(
            seed,
            "CPU and Metal seconds",
            *(sum(row[k] for row in times) for k in (0, 1)),
            "feasibility mismatches",
            sum(row[4] for row in times),
            "strict misses",
            sum(row[5] for row in times),
        )
    if any(row[4] or row[5] for run in runs for row in run["samples"]):
        raise SystemExit("Metal accuracy checks failed. See the saved report.")
