"""GPU parity job: ``parity.py`` on a GPU with the full protocol.

Defaults: the 5 legacy seeds plus 50 random topology seeds (2 random + 1 saturated point
each); impls ref, refin, fast (default engine per point), fastb (default engine, vmap over
a topology's points: the optimizer path, elementwise level form on GPU), plain (no core
refinement, reported only) and dense.  Resumable; ``--shard i/n`` splits topologies.
Refuses a non-GPU backend unless ``--allow-cpu``.

Pass: every fast / fastb / dense (and, when requested, jointb / noshare / scatterb / ewb) point within max(1e-12 loss, 1e-9 grad, 10x the measured
conditioning floor) of the refined reference, and equal feasibility everywhere.

    XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/gpu_parity.py --out results_parity_gpu.jsonl
"""

import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    argv = sys.argv[1:]
    allow_cpu = "--allow-cpu" in argv
    argv = [a for a in argv if a != "--allow-cpu"]
    import jax

    if jax.default_backend() != "gpu" and not allow_cpu:
        sys.exit(f"backend is {jax.default_backend()!r}, not gpu (pass --allow-cpu to override)")
    defaults = {"--random-seeds": ["50"], "--impls": ["ref", "refin", "fast", "fastb", "plain", "dense"]}
    given = {a for a in argv if a.startswith("--")}
    merged = [t for k, v in defaults.items() if k not in given for t in (k, *v)]
    import parity

    s = parity.main(merged + argv, default_out="results_parity_gpu.jsonl")
    gated = ("fast", "fastb", "dense", "jointb", "noshare", "scatterb", "ewb")
    bad = {
        k: s.get(f"{k}_vs_refin.failures_beyond_10x_floor")
        for k in gated
        if s.get(f"{k}_vs_refin.failures_beyond_10x_floor")
    }
    feas = [k for k, v in s.items() if k.endswith("feasible_equal.all") and not v and k.split("_vs_")[0] in gated]
    print("plain (no core refinement, info only):", s.get("plain_vs_refin.failures_beyond_10x_floor"), flush=True)
    failed = bool(bad or feas or s.get("errors"))
    print(f"FAIL {bad} {feas}" if failed else "PASS", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
