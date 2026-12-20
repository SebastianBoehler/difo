"""Interleave Metal and native UIFO evaluations with the inputs from bench_lean.py."""

import argparse
import json
import platform
import zlib
from pathlib import Path
from time import perf_counter, process_time

import jax
import jax.numpy as jnp
import numpy as np

import difo
from difo.metal import Precise
from difo.reference import objective_x
from difo.utils import sigmoid_bounding


def objective_errors(result, reference):
    loss, aux = result
    expected, truth = reference
    if not all(np.isfinite(v).all() for v in jax.tree.leaves((result, reference))):
        raise FloatingPointError("Nonfinite Metal or CPU result")
    delta = np.abs(loss - expected)
    return {
        "loss_abs": delta,
        "loss_rel": delta / np.maximum(np.abs(expected), 1e-300),
        "feasibility_mismatch": np.asarray(aux["is_feasible"] != truth["is_feasible"]).reshape(-1),
    }


def errors(result, reference):
    (value, grad), (truth, target) = result, reference
    if not np.isfinite(grad).all() or not np.isfinite(target).all():
        raise FloatingPointError("Nonfinite Metal or CPU gradient")
    err = objective_errors(value, truth)
    norms = np.linalg.norm(target, axis=1)
    err["grad_rel"] = np.linalg.norm(grad - target, axis=1) / np.where(norms > 0, norms, 1)
    return err


def strict_misses(err, *, grad=True):
    missed = err["loss_rel"] > 1e-12
    if grad:
        missed |= err["grad_rel"] > 1e-9
    return np.flatnonzero(missed)


def compare(x, metal, cpu, seed, label):
    # Keep the native batch shape fixed for both the comparison and conditioning probe.
    reference = jax.device_get(cpu(x))
    err = errors(metal.value_and_grad_aux(x), reference)
    report = {key: float(v.max()) for key, v in err.items() if key != "feasibility_mismatch"}
    report["feasibility_mismatches"] = int(err["feasibility_mismatch"].sum())
    report["rows"] = len(x)
    misses = strict_misses(err)
    report["strict_misses"] = []
    if len(misses):
        jitter = x.copy()
        for i in misses:
            rng = np.random.default_rng(zlib.crc32(f"{seed}:{label}:{i}".encode()))
            jitter[i] *= 1 + np.finfo(float).eps * rng.choice([-1.0, 1.0], x.shape[1])
        floor = errors(jax.device_get(cpu(jitter)), reference)
        for i in misses:
            row = dict(index=int(i))
            for k in ("loss_rel", "grad_rel"):
                row[k] = float(err[k][i])
                row[f"native_perturbation_{k}"] = float(floor[k][i])
            report["strict_misses"].append(row)
    return report


def measure(metal, cpu, x, grad, reps, fresh=None):
    calls = {"cpu": cpu, "metal": metal.value_and_grad_aux if grad else metal}
    result = {k: jax.device_get(fn(x)) for k, fn in calls.items()}
    for a, b in zip(jax.tree.leaves(result["metal"]), jax.tree.leaves(result["cpu"]), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-9, equal_nan=False)
    samples = []
    checks = []
    for i in range(reps):
        sample = {}
        outputs = {}
        batch = x if fresh is None else fresh[i]
        for name in calls if i % 2 == 0 else reversed(calls):
            start_cpu = process_time()
            start = perf_counter()
            out = jax.block_until_ready(calls[name](batch))
            sample[name] = (perf_counter() - start) * 1000
            sample[name + "_process"] = (process_time() - start_cpu) * 1000
            outputs[name] = out
            if name == "metal":
                sample["gpu_sum"] = metal.gpu_seconds * 1000
        if fresh is None:
            for a, b in zip(jax.tree.leaves(outputs["metal"]), jax.tree.leaves(result["metal"]), strict=True):
                np.testing.assert_array_equal(a, b)
        else:
            compare_output = errors if grad else objective_errors
            checks.append(compare_output(outputs["metal"], jax.device_get(outputs["cpu"])))
        samples.append(sample)
    stats = {k: np.percentile([s[k] for s in samples], [25, 50, 75]).tolist() for k in samples[0]}
    label = "fixed" if fresh is None else "changing"
    print(label, len(x), "vg" if grad else "value", {k: round(v[1], 3) for k, v in stats.items()}, flush=True)
    timing = dict(batch=len(x), grad=grad, quartiles_ms=stats, samples_ms=samples)
    if checks:
        err = jax.tree.map(lambda *arrays: np.concatenate(arrays), *checks)
        timing["max_loss_rel"] = float(err["loss_rel"].max())
        if grad:
            timing["max_grad_rel"] = float(err["grad_rel"].max())
        timing["strict_misses"] = strict_misses(err, grad=grad).tolist()
        timing["feasibility_mismatches"] = int(err["feasibility_mismatch"].sum())
    else:
        timing["dispatches"] = metal.dispatches
    return timing


def edge_logits(n_params, seed, block=0):
    z = np.random.default_rng(block).normal(0, 2, (192, n_params))
    rng = np.random.default_rng(seed + block)
    mask = rng.random(z.shape) < 0.5
    z[mask] = rng.choice([-1, 1], mask.sum()) * rng.uniform(15, 27, mask.sum())
    return z


def benchmark(seed, reps, designs):
    p = difo.make_fast_problem(seed)
    obj = objective_x(p, p._eval_core)
    value = jax.jit(jax.vmap(obj))
    vg = jax.jit(jax.vmap(jax.value_and_grad(obj, has_aux=True)))
    metal = Precise(p)
    bounded = jax.vmap(lambda row: sigmoid_bounding(row, jnp.asarray(p.bounds)))
    record = dict(seed=seed, timings=[], changing=[], checks={})
    for n in (1, 8, 32) if seed == 1491006541 else (32,):
        z = np.random.default_rng(n).normal(0, 2, (n, p.n_params))
        x = np.asarray(bounded(jnp.asarray(z)))
        for grad, cpu in ((False, value), (True, vg)):
            record["timings"].append(measure(metal, cpu, x, grad, reps))
        record["checks"][f"random_{n}"] = compare(x, metal, vg, seed, f"random_{n}")
        if seed == 1491006541:
            # The native solver can reuse state for identical inputs. Also time fresh designs.
            logits = np.random.default_rng(n).normal(0, 2, ((reps + 1) * n, p.n_params))
            batches = np.asarray(bounded(logits)).reshape(reps + 1, n, p.n_params)
            for grad, cpu in ((False, value), (True, vg)):
                record["changing"].append(measure(metal, cpu, batches[0], grad, reps, batches[1:]))
    edge = np.asarray(bounded(edge_logits(p.n_params, seed)))
    for i in range(0, len(edge), 32):
        label = f"edge_{i}"
        record["checks"][label] = compare(edge[i : i + 32], metal, vg, seed, label)
    points = [row["best_bounded"] for row in designs if row["topology_seed"] == seed]
    if points:
        x = np.asarray(points, dtype=float)
        record["checks"]["optimized"] = compare(x, metal, vg, seed, "optimized")
        record["timings"].append(measure(metal, vg, x, True, reps))
    print("Strict misses", {k: r["strict_misses"] for k, r in record["checks"].items() if r["strict_misses"]})
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, nargs="+", default=[1491006541, 42, 2140138500])
    parser.add_argument("--reps", type=int, default=21)
    parser.add_argument("--designs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.reps <= 0:
        parser.error("--reps must be positive")
    difo.configure(profile="cold-fused", device="cpu")
    designs = [json.loads(line) for line in args.designs.read_text().splitlines()] if args.designs else []
    result = dict(macOS=platform.mac_ver()[0], jax=jax.__version__, cases=[])
    for seed in args.seed:
        result["cases"].append(benchmark(seed, args.reps, designs))
        args.out.write_text(json.dumps(result, allow_nan=False) + "\n")
    checks = (check for case in result["cases"] for check in (*case["checks"].values(), *case["changing"]))
    if any(check["strict_misses"] or check["feasibility_mismatches"] for check in checks):
        raise SystemExit("Metal accuracy checks failed. See the saved report.")


if __name__ == "__main__":
    main()
