"""Paired UIFO screening trials. See docs/metal.md for the protocol."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter, process_time

import jax
import numpy as np

import difo
from difo import _native
from difo.metal import Screen
from difo.utils import sigmoid_bounding


def compare(gpu, cpu):
    values, losses, violations = map(np.asarray, gpu)
    reference, truth, constraints = map(np.asarray, cpu)
    if not all(np.isfinite(v).all() for v in (values, losses, violations, reference, truth, constraints)):
        raise FloatingPointError("Nonfinite Metal or CPU output")
    error = np.abs(losses - truth)
    k = min(len(values), 10)
    best = np.argsort(reference)[:k]
    order = np.argsort(values)
    return dict(
        max_error=float(error.max()),
        median_error=float(np.median(error)),
        top_k=k,
        top_k_hits=int(np.isin(best, order[:k]).sum()),
        shortlist_hits=int(np.isin(best, order[: 4 * k]).sum()),
        violation_mismatches=int(np.count_nonzero((violations > 0) != (constraints > 0))),
        best_regret=float(reference[order[0]] - reference[best[0]]),
    )


def measure(screen, cpu, x, reps):
    calls = {"metal": screen, "cpu": cpu}
    results = {name: jax.block_until_ready(fn(x)) for name, fn in calls.items()}
    samples = []
    count = 40 if len(x) == 192 else 8
    screen.shortlist(x, count)
    for i in range(reps):
        sample = {}
        for name in list(calls) if i % 2 == 0 else reversed(calls):
            start_cpu = process_time()
            start = perf_counter()
            result = jax.block_until_ready(calls[name](x))
            sample[name] = (perf_counter() - start) * 1000
            sample[f"{name}_process"] = (process_time() - start_cpu) * 1000
            if name == "metal":
                np.testing.assert_array_equal(result[1], results[name][1])
                prep, compute = np.sum(screen.seconds, axis=0)
                sample.update(prep=prep * 1000, gpu_sum=compute * 1000)
        start = perf_counter()
        ids, scores = screen.shortlist(x, count)
        sample["screen_and_rescore"] = (perf_counter() - start) * 1000
        np.testing.assert_allclose(scores, np.asarray(results["cpu"][0])[ids], rtol=1e-12, atol=1e-12)
        samples.append(sample)
    return dict(batch=len(x), rescored=count, samples_ms=samples, **compare(results["metal"], results["cpu"]))


def benchmark(seed, reps, designs):
    p = difo.make_fast_problem(seed)

    def objective(x):
        _, loss, penalty, violations = p._eval_core(x)
        return loss + penalty, loss, violations

    cpu = jax.jit(jax.vmap(objective))
    t = perf_counter()
    screen = Screen(p)
    record = dict(seed=seed, setup_s=perf_counter() - t)
    z = np.random.default_rng(0).normal(0, 2, (192, p.n_params))
    bounded = jax.jit(jax.vmap(lambda row: sigmoid_bounding(row, p.bounds)))
    x = bounded(z)
    for batch in (32, 192):
        record[str(batch)] = measure(screen, cpu, x[:batch], reps)
    record["populations"] = []
    for trial in range(1, 10):
        population = bounded(np.random.default_rng(trial).normal(0, 2, z.shape))
        record["populations"].append(compare(screen(population), cpu(population)))
    rng = np.random.default_rng(seed)
    mask = rng.random(z.shape) < 0.5
    z[mask] = rng.choice([-1, 1], mask.sum()) * rng.uniform(15, 27, mask.sum())
    edge = bounded(z)

    def stress(batch):
        try:
            return compare(screen(batch), cpu(batch))
        except FloatingPointError as error:
            return {"failed": str(error)}

    record["edge"] = stress(edge)
    if designs:
        points = [json.loads(line) for line in designs.read_text().splitlines()]
        points = [d["best_bounded"] for d in points if d["topology_seed"] == seed]
        if points:
            x = np.asarray(points, dtype=float)
            record["optimized"] = stress(x)
            record["individual_optimized"] = [stress(row[None]) for row in x]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, nargs="+", default=[1491006541, 2140138500, 42])
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--designs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    difo.configure(profile="cold-fused", device="cpu")
    if not _native.available() or jax.default_backend() != "cpu":
        raise RuntimeError("Requires the native CPU reference and JAX CPU")
    if args.reps <= 0:
        parser.error("--reps must be positive")
    result = dict(macOS=platform.mac_ver()[0], jax=jax.__version__, cases=[])
    for seed in args.seed:
        record = benchmark(seed, args.reps, args.designs)
        result["cases"].append(record)
        args.out.write_text(json.dumps(result, allow_nan=False) + "\n")
        print(seed, "setup seconds", record["setup_s"], flush=True)
        for key in ("32", "192"):
            samples = record[key]["samples_ms"]
            print(key, {k: round(float(np.median([s[k] for s in samples])), 3) for k in samples[0]}, flush=True)
        print("stress", record["edge"], record.get("optimized"), flush=True)


if __name__ == "__main__":
    main()
