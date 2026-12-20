"""Time a short, changing batch of UIFO starts and rescore endpoints on the CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
import optax

import difo
from difo.metal import Precise
from difo.reference import objective_x
from difo.utils import sigmoid_bounding

from .bench_precise import errors, strict_misses

BATCH, STEPS, RATE = 32, 128, 0.02


def transforms(p):
    obj = objective_x(p, p._eval_core)
    reference = jax.jit(jax.vmap(jax.value_and_grad(obj, has_aux=True)))
    bounded = jax.jit(jax.vmap(lambda row: sigmoid_bounding(row, p.bounds)))
    return reference, bounded


def prepare(seed):
    p = difo.make_fast_problem(seed)
    reference, bounded = transforms(p)
    solver = Precise(p)
    z = np.random.default_rng(BATCH).normal(0, 2, (BATCH, p.n_params))
    adam = optax.adam(RATE)
    state = adam.init(z)

    @jax.jit
    def advance(z, state, gradient):
        _, pull = jax.vjp(bounded, z)
        updates, state = adam.update(pull(gradient)[0], state, z)
        return optax.apply_updates(z, updates), state

    return reference, solver, z, state, bounded, advance


def benchmark():
    seed = 1491006541
    reference, solver, z, state, bounded, advance = prepare(seed)
    start = bounded(z)
    initial = jax.device_get(reference(start))
    jax.block_until_ready(advance(z, state, solver.value_and_grad(start)[1]))
    elapsed = []
    calls = []
    for _ in range(STEPS):
        t = perf_counter()
        _, gradient = solver.value_and_grad(bounded(z))
        calls.append(solver.dispatches)
        z, state = jax.block_until_ready(advance(z, state, gradient))
        elapsed.append(perf_counter() - t)

    x = bounded(z)
    final = jax.device_get(reference(x))
    err = errors(solver.value_and_grad_aux(x), final)
    (loss0, aux0), _ = initial
    (loss1, aux1), _ = final
    return dict(
        topology=seed,
        batch=BATCH,
        steps=STEPS,
        learning_rate=RATE,
        seconds=sum(elapsed),
        evaluations_per_second=BATCH * STEPS / sum(elapsed),
        before_median=float(np.median(loss0)),
        after_median=float(np.median(loss1)),
        improved=int(np.count_nonzero(loss1 < loss0)),
        feasible_before=int(np.sum(aux0["is_feasible"])),
        feasible_after=int(np.sum(aux1["is_feasible"])),
        final_max_loss_abs=float(err["loss_abs"].max()),
        final_max_loss_rel=float(err["loss_rel"].max()),
        final_max_grad_rel=float(err["grad_rel"].max()),
        strict_misses=strict_misses(err).tolist(),
        feasibility_mismatches=int(err["feasibility_mismatch"].sum()),
        step_seconds=elapsed,
        dispatches=calls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    difo.configure(profile="cold-fused", device="cpu")
    result = benchmark()
    args.out.write_text(json.dumps(result, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if not isinstance(v, list)})
    if result["strict_misses"] or result["feasibility_mismatches"]:
        raise SystemExit("Metal accuracy checks failed. See the saved report.")
