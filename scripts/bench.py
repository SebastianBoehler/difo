"""Throughput of differometor vs the fast cores through dfbench's objective path
(z space, ``jit(vmap(value_and_grad))`` of ``objective_function_aux``).  Each
(config, batch) runs in its own subprocess, so peak memory is clean and an OOM of the
original simulator does not stop the sweep.

    XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/bench.py --batches 1 8 32 \
        --configs differometor root:0:0 root:3:0 root:3:2 dense:3:2 --out results_bench.json

config = differometor | KIND:CARRIER_REFINE:CORE_REFINE   (KIND in root, dense; root:3:2 is the default engine)
--grid picks a frequency grid (``differometor_fast.grids``; default dfbench's broadband grid).
Recorded: first-call (compile) time, median / min wall time, designs per second, XLA
temp memory (memory_analysis) and the device's peak bytes in use.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def single(seed, config, batch, reps, grid):
    import jax
    import jax.numpy as jnp
    import numpy as np

    import differometor_fast as dff
    from differometor_fast.utils import sigmoid_bounding

    prob = dff.make_uifo_problem(grid, size=3, topology_seed=seed)
    if config != "differometor":
        kind, carrier, core = config.split(":")
        dff.patch_uifo_problem(prob, kind, carrier_refine=int(carrier), core_refine=int(core), allow_unverified=True)
    b = jnp.asarray(prob.bounds)
    f = jax.jit(
        jax.vmap(jax.value_and_grad(lambda z: prob.objective_function_aux(sigmoid_bounding(z, b)), has_aux=True))
    )
    z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (batch, prob.n_params)))
    row = dict(seed=seed, grid=grid, config=config, batch=batch, device=str(jax.devices()[0]))
    try:
        t = time.perf_counter()
        compiled = f.lower(z).compile()
        row["compile_s"] = time.perf_counter() - t
        mem = compiled.memory_analysis()
        row["temp_bytes"] = int(getattr(mem, "temp_size_in_bytes", -1)) if mem is not None else -1
        jax.block_until_ready(compiled(z))
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            jax.block_until_ready(compiled(z))
            ts.append(time.perf_counter() - t)
        row.update(median_s=statistics.median(ts), min_s=min(ts), designs_per_s=batch / statistics.median(ts))
        st = jax.devices()[0].memory_stats() or {}
        row["peak_bytes_in_use"] = int(st.get("peak_bytes_in_use", -1))
    except Exception as exc:  # e.g. RESOURCE_EXHAUSTED for the original simulator at large batches
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    print("ROW " + json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1491006541)
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 32])
    ap.add_argument("--configs", nargs="+", default=["differometor", "root:0:0", "root:3:0", "root:3:2", "dense:3:2"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--grid", default="dfbench:broadband")
    ap.add_argument("--out", default="results_bench.json")
    ap.add_argument("--single", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.single:
        return single(a.seed, a.single[0], int(a.single[1]), a.reps, a.grid)
    rows = []
    for batch in a.batches:
        for c in a.configs:
            p = subprocess.run(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--seed",
                    str(a.seed),
                    "--reps",
                    str(a.reps),
                    "--grid",
                    a.grid,
                    "--single",
                    c,
                    str(batch),
                ],
                capture_output=True,
                text=True,
            )
            ln = [x for x in p.stdout.splitlines() if x.startswith("ROW ")]
            rows.append(
                json.loads(ln[-1][4:]) if ln else dict(config=c, batch=batch, error=(p.stderr or p.stdout)[-800:])
            )
            print(json.dumps(rows[-1]), flush=True)
            with open(a.out, "w") as fh:
                json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
