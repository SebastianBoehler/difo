"""Audit the refined Metal solver on bounded library designs or seeded edge cases."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import jax
import numpy as np

import difo
from difo.metal import Precise
from difo.reference import objective_x
from difo.utils import sigmoid_bounding

from .bench_precise import compare, edge_logits
from .endpoints import parameter_keys


def library_batches(path):
    # A seed can refer to several rotated layouts. Require exact parameter keys.
    layouts = defaultdict(list)
    for entry in json.loads(path.read_text())["entries"]:
        layouts[entry["topology"]].append(entry["kv"])
    if not layouts:
        raise ValueError("Empty endpoint library")
    for index, (topology, records) in enumerate(layouts.items()):
        p = difo.make_fast_problem(topology=topology)
        keys = parameter_keys(p)
        expected = set(keys)
        if p._topology_string != topology or any(r.keys() != expected for r in records):
            raise ValueError(f"Layout or parameter mismatch at library layout {index}")
        x = np.asarray([[record[key] for key in keys] for record in records], dtype=np.float64)
        lo, hi = np.asarray(p.bounds)
        if not np.all((x >= lo) & (x <= hi)):
            raise ValueError(f"Invalid bounded values at library layout {index}")
        yield index, p, [("library", x)]


def edge_batches():
    for seed in (2140138500, 1491006541, 42, *range(310, 322), 1795982962):
        p = difo.make_fast_problem(seed)
        batches = []
        for block in range(8):
            x = np.asarray(sigmoid_bounding(edge_logits(p.n_params, seed, block), p.bounds))
            for i in range(0, len(x), 32):
                batches.append((f"block_{block}_row_{i}", x[i : i + 32]))
        yield seed, p, batches


def audit(key, problem, batches):
    cpu = jax.jit(jax.vmap(jax.value_and_grad(objective_x(problem, problem._eval_core), has_aux=True)))
    solver = Precise(problem)
    checks = {}
    for label, x in batches:
        try:
            checks[label] = compare(x, solver, cpu, key, label)
        except (FloatingPointError, RuntimeError) as error:
            checks[label] = {"rows": len(x), "failed": str(error)}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="Local endpoint_library.json in the submission format")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    difo.configure(profile="cold-fused", device="cpu")
    cases = library_batches(args.library) if args.library else edge_batches()
    result = {"source": "library" if args.library else "edge", "checks": {}}
    failures = misses = flips = rows = 0
    for i, (key, p, batches) in enumerate(cases, start=1):
        checks = audit(key, p, batches)
        result["checks"][key] = checks
        for check in checks.values():
            rows += check["rows"]
            if "failed" in check:
                failures += check["rows"]
            else:
                misses += len(check["strict_misses"])
                flips += check["feasibility_mismatches"]
        if i % 10 == 0:
            jax.clear_caches()
        print(i, "layouts", rows, "rows", failures, "failed rows", misses, "strict misses", flips, "flips", flush=True)
        args.out.write_text(json.dumps(result, allow_nan=False) + "\n")
    if failures or misses or flips:
        raise SystemExit("Metal accuracy checks failed. See the saved report.")


if __name__ == "__main__":
    main()
