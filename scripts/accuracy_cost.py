"""Warm timings of the native engine for the accuracy work: one process per (tree, case, grid).

    python scripts/accuracy_cost.py worker CASE POINTS            # prints one JSON line
    python scripts/accuracy_cost.py pair OLD_SRC NEW_SRC --cases ... --points 100 1000 --rounds 3

``pair`` alternates fresh processes of the two source trees (``PYTHONPATH``) and reports the
median of each workload over rounds: eager ``simulate``, ``value_and_grad`` of the mean log
sensitivity, and a batch of 32 designs (``simulate_batch``, batched ``value_and_grad``).
Run it under the shared benchmark lock (``lockf -k /tmp/feyer-bench.lock``).
"""

import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def worker(case, points):
    sys.path.insert(0, HERE)
    import warnings

    warnings.filterwarnings("ignore")
    import accuracy_matrix as M
    import compare_cases as C

    import difo

    arrays, ports, x0 = M.build(case, points)
    loss = difo.losses.MeanLogSensitivity(ports)
    props = None
    try:
        _, pairs = C.make(case, difo.setups)
        props = C.properties(pairs)
    except Exception:  # noqa: BLE001
        props = ["length"] * x0.size
    X = C.designs(x0, props, 64, seed=1)

    def timed(call, inputs, repeats):
        call(inputs[0])
        samples = []
        for k in range(repeats):
            t = time.perf_counter()
            call(inputs[(k + 1) % len(inputs)])
            samples.append(time.perf_counter() - t)
        return statistics.median(samples)

    budget = 3 if points >= 1000 else 15
    row = dict(case=case, points=points)
    row["eager"] = timed(lambda x: difo.simulate(x, **arrays), X, budget)
    row["grad"] = timed(lambda x: difo.value_and_grad(loss, x, arrays), X, budget)
    if points < 1000:
        B = [X[i : i + 32] for i in range(0, 64, 32)]
        row["batch32"] = timed(lambda x: difo.simulate_batch(x, arrays), B, 3)
        row["batch32_grad"] = timed(lambda x: difo.value_and_grad(loss, x, arrays), B, 3)
    print(json.dumps(row), flush=True)


def pair(old, new, cases, points, rounds):
    results = {}
    for _ in range(rounds):
        for case in cases:
            for p in points:
                for label, src in (("old", old), ("new", new)):
                    env = dict(os.environ, PYTHONPATH=src)
                    out = subprocess.run(
                        [sys.executable, __file__, "worker", case, str(p)], env=env, capture_output=True, text=True
                    )
                    line = [x for x in out.stdout.splitlines() if x.startswith("{")]
                    if not line:
                        print(case, p, label, "failed", out.stderr[-500:], flush=True)
                        continue
                    row = json.loads(line[-1])
                    for k, v in row.items():
                        if k not in ("case", "points"):
                            results.setdefault((case, p, k), {}).setdefault(label, []).append(v)
    table = []
    for (case, p, k), v in results.items():
        o, n = statistics.median(v.get("old", [np.nan])), statistics.median(v.get("new", [np.nan]))
        table.append(dict(case=case, points=p, workload=k, old_ms=o * 1e3, new_ms=n * 1e3, ratio=n / o))
        print(f"{case:16s} {p:5d} {k:13s} {o * 1e3:9.3f} ms -> {n * 1e3:9.3f} ms  x{n / o:.3f}", flush=True)
    return table


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("mode")
        ap.add_argument("old")
        ap.add_argument("new")
        ap.add_argument("--cases", nargs="+", default=["aligo", "voyager", "voyager-am", "uifo3", "uifo4"])
        ap.add_argument("--points", nargs="+", type=int, default=[100, 1000])
        ap.add_argument("--rounds", type=int, default=3)
        ap.add_argument("--out", default="")
        a = ap.parse_args()
        table = pair(a.old, a.new, a.cases, a.points, a.rounds)
        if a.out:
            json.dump(table, open(a.out, "w"), indent=1)
