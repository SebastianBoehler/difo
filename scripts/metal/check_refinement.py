"""Reproduce the slow-convergence neighborhoods and check each design separately."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

import difo
from difo.metal import Precise
from difo.reference import objective_x
from difo.utils import sigmoid_bounding

from .bench_precise import edge_logits, errors, strict_misses

SEED = 2140138500


def neighborhoods(problem):
    center = edge_logits(problem.n_params, SEED, block=4)[111]
    for keys, scales in (
        (range(48, 54), (0.1, 0.25, 0.5)),
        (range(54, 62), (0.15, 0.35, 0.6)),
        (range(62, 70), (0.1, 0.3, 0.55)),
    ):
        for key in keys:
            offsets = np.random.default_rng(key).normal(size=(32, problem.n_params))
            for scale in scales:
                rows = np.asarray(sigmoid_bounding(center + scale * offsets, problem.bounds))
                for i, row in enumerate(rows):
                    yield (key, scale, i), row[None, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    difo.configure(profile="cold-fused", device="cpu")
    problem = difo.make_fast_problem(SEED)
    objective = objective_x(problem, problem._eval_core)
    reference = jax.jit(jax.vmap(jax.value_and_grad(objective, has_aux=True)))
    solver = Precise(problem)
    records = []
    for case, x in neighborhoods(problem):
        record = {"case": case}
        records.append(record)
        truth = jax.device_get(reference(x))
        try:
            err = errors(solver.value_and_grad_aux(x), truth)
        except (FloatingPointError, RuntimeError) as error:
            record["failed"] = str(error)
            continue
        record.update(
            loss_rel=float(err["loss_rel"][0]),
            grad_rel=float(err["grad_rel"][0]),
            missed=bool(strict_misses(err).size),
            feasibility_mismatch=bool(err["feasibility_mismatch"][0]),
        )
    args.out.write_text(json.dumps(records, allow_nan=False) + "\n")
    failures = sum("failed" in r or r["missed"] or r["feasibility_mismatch"] for r in records)
    print(f"{failures} failures across {len(records)} individual designs")
    if failures:
        raise SystemExit("Refinement checks failed. See the saved report.")


if __name__ == "__main__":
    main()
