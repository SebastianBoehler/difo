"""Interleaved A/B benchmark of core options on one problem (robust to load drift on shared machines).

All variants are compiled in one process on the same inputs, then called in alternation
(round-robin, --rounds rounds); per variant: median / min call time, compile seconds, XLA
temp bytes, and the agreement with the first variant (loss bit-equal, max relative loss and
gradient differences).

    python scripts/bench_lean.py --variants elementwise scatter --modes vg value \
        --batches 1 2 8 16 32 --out bench_lean_gpu.json

A variant is "<level form>[+joint]": level form scatter | elementwise | auto (the backend
default); "+joint" joint component evaluation.  The rows in docs/profile/bench_lean_*.json
also name options that were removed after that study (concat, +sc, +nodeps, +views; see the
git history before the cleanup commit).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def options(variant):
    level, *flags = variant.split("+")
    return dict(level_mode=None if level == "auto" else level, joint_entries="joint" in flags)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["elementwise", "scatter"])
    ap.add_argument("--modes", nargs="+", default=["vg", "value"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--seed", type=int, default=1491006541)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--out", default="bench_lean.json")
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    import differometor_fast as dff
    from differometor_fast import reference as R
    from differometor_fast.utils import sigmoid_bounding

    prob = UIFOProblem(size=3, topology_seed=a.seed)
    cores = {v: dff.make_eval_core(prob, **options(v)) for v in a.variants}
    rows = json.load(open(a.out)) if os.path.exists(a.out) else []
    for mode in a.modes:
        for b in a.batches:
            z = np.random.default_rng(b).normal(0, 2, (b, prob.n_params))
            x = jax.vmap(lambda z: sigmoid_bounding(z, jnp.asarray(prob.bounds)))(jnp.asarray(z))
            fns, info = {}, {}
            for v, core in cores.items():
                obj = R.objective_x(prob, core)
                g = (lambda x, obj=obj: obj(x)[0]) if mode == "value" else jax.value_and_grad(obj, has_aux=True)
                t = time.perf_counter()
                c = jax.jit(jax.vmap(g)).lower(x).compile()
                info[v] = dict(
                    compile_s=time.perf_counter() - t,
                    temp_bytes=int(c.memory_analysis().temp_size_in_bytes),
                    out=jax.device_get(c(x)),
                )
                fns[v] = c
            ts = {v: [] for v in fns}
            for _ in range(a.rounds):
                for v, c in fns.items():
                    t = time.perf_counter()
                    jax.block_until_ready(c(x))
                    ts[v].append(time.perf_counter() - t)
            base = a.variants[0]
            o0 = info[base]["out"]
            l0 = np.asarray(o0 if mode == "value" else o0[0][0])
            for v in fns:
                o = info[v]["out"]
                lv = np.asarray(o if mode == "value" else o[0][0])
                row = dict(
                    variant=v,
                    mode=mode,
                    batch=b,
                    seed=a.seed,
                    backend=jax.default_backend(),
                    median_ms=1e3 * statistics.median(ts[v]),
                    min_ms=1e3 * min(ts[v]),
                    compile_s=info[v]["compile_s"],
                    temp_bytes=info[v]["temp_bytes"],
                    loss_bit_equal=bool(np.array_equal(lv, l0)),
                    loss_rel_max=float(np.max(np.abs(lv - l0) / np.abs(l0))),
                    load=os.getloadavg()[0],
                )
                if mode == "vg":
                    g0, gv = np.asarray(o0[1]), np.asarray(o[1])
                    row["grad_rel_max"] = float(np.max(np.linalg.norm(gv - g0, axis=1) / np.linalg.norm(g0, axis=1)))
                row["speedup_vs_" + base] = statistics.median(ts[base]) / statistics.median(ts[v])
                rows.append(row)
                print(json.dumps(row), flush=True)
            with open(a.out, "w") as fh:
                json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
