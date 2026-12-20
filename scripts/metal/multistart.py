"""Generate CPU-checked training rows and a short-run UIFO donor library on Apple Silicon."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

import difo
from difo.metal import Precise

from .bench_precise import errors, strict_misses
from .endpoints import MAX_LOSS, PER_LAYOUT, candidates, parameter_keys, select
from .trajectory import BATCH, STEPS, transforms

CUT, SURVIVORS, CHECKPOINT = 24, 12, 12


def shortlist(problem, bounded, z):
    # Rank every transplant on the native CPU. Very weak donors can fail
    # refinement even when none of the selected designs need extra corrections.
    score = jax.jit(jax.vmap(problem.objective_function))
    x = bounded(z)
    objective = np.concatenate([np.asarray(score(x[i : i + 200])) for i in range(0, len(z), 200)])
    if not np.isfinite(objective).all():
        raise FloatingPointError("Nonfinite native screen")
    return np.argsort(objective, kind="stable")[:BATCH]


def optimizer(bounded):
    # Clip each start independently, including when a neighbor violates a power limit.
    adam = optax.adam(optax.linear_schedule(0.2, 0.02, 512), b2=0.99)

    @jax.jit
    def advance(z, state, gradient):
        _, pull = jax.vjp(bounded, z)
        dz = pull(gradient)[0]
        dz /= jnp.maximum(1, jnp.linalg.norm(dz, axis=1, keepdims=True) + 1e-12)
        updates, state = adam.update(dz, state, z)
        return optax.apply_updates(z, updates), state

    return adam.init, advance


def snapshot(step, starts, x, result):
    (objective, aux), gradient = result
    return dict(
        start=starts,
        step=np.full(len(x), step),
        x=x,
        gradient=gradient,
        objective=objective,
        loss=aux["sensitivity_loss"],
        feasible=aux["is_feasible"],
        penalty=aux["penalty"],
    )


def retain(best, current):
    # Until a start becomes feasible, keep its lowest penalized training example.
    idx = current["start"]
    feasible = current["feasible"]
    better = np.where(feasible, current["loss"] < best["loss"][idx], current["objective"] < best["objective"][idx])
    take = (feasible & ~best["feasible"][idx]) | ((feasible == best["feasible"][idx]) & better)
    for k in best:
        best[k][idx[take]] = current[k][take]


def admitted(row, bounds):
    return select(np.where(row["feasible"], row["loss"], np.inf), row["x"], bounds)


def optimize(solver, z, bounded, bounds):
    init, advance = optimizer(bounded)
    state = init(z)
    checkpoints = []
    elapsed = []
    starts = np.arange(len(z))
    evaluations = 0
    for step in range(STEPS):
        t = perf_counter()
        x = np.asarray(bounded(z))
        row = snapshot(step, starts, x, solver.value_and_grad_aux(x))
        evaluations += len(z)
        if step == 0:
            best = {k: v.copy() for k, v in row.items()}
        else:
            retain(best, row)
        # Stop when four distinct candidates have nonpositive mean log loss.
        chosen = admitted(best, bounds)
        complete = len(chosen) == PER_LAYOUT and best["loss"][chosen[-1]] <= 0
        last = complete or step + 1 == STEPS
        if step == 0 or (step + 1) % CHECKPOINT == 0 or last:
            checkpoints.append(row)
        if not last:
            z, state = jax.block_until_ready(advance(z, state, row["gradient"]))
            if step + 1 == CUT:
                # Keep the best feasible starts and their individual Adam moments.
                score = np.where(best["feasible"], best["loss"], best["objective"])
                starts = np.lexsort((score, ~best["feasible"]))[:SURVIVORS]
                z = z[starts]
                state = jax.tree.map(lambda v: v[starts] if v.ndim else v, state)
        elapsed.append(perf_counter() - t)
        if last:
            break
    return checkpoints, best, elapsed, evaluations


def verify(reference, row):
    # Check the gradients originally used in the search, without another Metal solve.
    # Bound native working storage independently of the checkpoint count.
    x = row["x"]
    batches = [jax.device_get(reference(x[i : i + BATCH])) for i in range(0, len(x), BATCH)]
    truth = jax.tree.map(lambda *parts: np.concatenate(parts), *batches)
    observed = ((row["objective"], {"is_feasible": row["feasible"]}), row["gradient"])
    err = errors(observed, truth)
    bad = np.union1d(strict_misses(err), np.flatnonzero(err["feasibility_mismatch"]))
    if bad.size:
        raise ArithmeticError(
            f"Native check failed at starts {row['start'][bad].tolist()}, steps {row['step'][bad].tolist()}"
        )
    ref_loss = truth[0][1]["sensitivity_loss"]
    np.testing.assert_allclose(row["loss"], ref_loss, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(row["penalty"], truth[0][1]["penalty"], rtol=1e-12, atol=1e-12)
    return ref_loss, {k: float(err[k].max()) for k in ("loss_rel", "grad_rel")}


def dataset(path, seed, problem, donors, data):
    data["donor"] = donors[data["start"]]
    # The retained best can coincide with a periodic checkpoint.
    _, indices = np.unique(data["x"], axis=0, return_index=True)
    indices.sort()
    data = {k: v[indices] for k, v in data.items()}
    np.savez(
        path,
        **data,
        topology_seed=seed,
        topology=problem._topology_string,
        keys=parameter_keys(problem),
        bounds=np.asarray(problem.bounds),
    )
    return len(indices), int(data["feasible"].sum())


def run(seed, entries, out):
    start = perf_counter()
    p = difo.make_fast_problem(seed)
    reference, bounded = transforms(p)
    solver = Precise(p)
    bounds = np.asarray(p.bounds)
    t0 = perf_counter()
    donors, z = candidates(p, entries)
    if len(z) < BATCH:
        raise ValueError(f"Need {BATCH} donors outside the target's rotation orbit")
    ix = shortlist(p, bounded, z)
    t1 = perf_counter()
    checkpoints, best, elapsed, evaluations = optimize(solver, z[ix], bounded, bounds)
    # Release the retained Metal factors before allocating the native verification batch.
    del solver
    t2 = perf_counter()
    # Keep one native batch shape per layout. Include the retained states first
    # so their provenance wins if the same design occurs at a checkpoint.
    rows = [best, *checkpoints]
    data = {k: np.concatenate([r[k] for r in rows]) for k in best}
    losses, stats = verify(reference, data)
    native_loss = losses[:BATCH]
    accepted = admitted(dict(best, loss=native_loss), bounds)
    keys = parameter_keys(p)
    library = [
        dict(
            topology_seed=seed,
            topology=p._topology_string,
            loss=float(native_loss[i]),
            kv=dict(zip(keys, best["x"][i].tolist(), strict=True)),
            source=f"{seed}.npz#start={i}&step={best['step'][i]}",
        )
        for i in accepted
    ]
    t3 = perf_counter()
    count, feasible = dataset(out / f"{seed}.npz", seed, p, donors[ix], data)
    end = perf_counter()
    timing = dict(setup=t0 - start, screen=t1 - t0, search=t2 - t1, verify=t3 - t2, write=end - t3)
    result = dict(
        seed=seed,
        donors=len(z),
        calls=len(elapsed),
        evaluations=evaluations,
        seconds=timing,
        wall_seconds=end - start,
        step_seconds=elapsed,
        rows=count,
        feasible_rows=feasible,
        feasible_starts=int(best["feasible"].sum()),
        eligible=int(np.sum(best["feasible"] & (native_loss <= MAX_LOSS))),
        last_only=len(admitted(checkpoints[-1], bounds)),
        losses=[r["loss"] for r in library],
        max_grad_rel=stats["grad_rel"],
        max_loss_rel=stats["loss_rel"],
    )
    return result, library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for checked data and library")
    args = parser.parse_args()
    if len(set(args.seed)) != len(args.seed):
        parser.error("Use each seed once")
    start = perf_counter()
    difo.configure(profile="cold-fused", device="cpu")
    entries = json.loads(args.library.read_text())["entries"]
    args.out.mkdir(parents=True)
    records, library = [], []
    for seed in args.seed:
        record, accepted = run(seed, entries, args.out)
        records.append(record)
        library.extend(accepted)
        print({k: v for k, v in record.items() if k != "step_seconds"}, flush=True)
    (args.out / "endpoint_library.json").write_text(json.dumps(dict(entries=library), allow_nan=False) + "\n")
    summary = dict(seconds=perf_counter() - start, layouts=records)
    (args.out / "summary.json").write_text(json.dumps(summary, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
