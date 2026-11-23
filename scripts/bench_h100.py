"""Reference vs old vs new core on one GPU: the Oct 17 H100 protocol, extended.

The Oct 17 benchmark (Ferranti job 479903, ``bench/fastsim3/bench_fast.py``) timed
``jit(vmap(value_and_grad(objective_function_aux o sigmoid)))`` in dfbench's z space on
topology 1491006541 with ``z = rng(0).normal(0, 2, (batch, n))``, one subprocess per
(config, batch), 10 timed calls after the first.  This script keeps that path and adds the
quantities the technical report needs.  Configs:

  differometor  dfbench's own core (differometor 0.0.5): the reference
  old           the Oct 17 fast core, ``fastobj.install_fast_core(prob, "root", 3, 2)`` from
                the fastsim3 directory (``--old-root``)
  new           this package's default core (``patch_uifo_problem``), from PYTHONPATH

Per row: cold startup from process start (import, problem build, core install, trace and
compile, first call; ``startup_s``) and the Oct 17 ``first_call_s`` (trace, compile, first
call); median / min per-call latency and designs/s; XLA temporary bytes of the compiled
call (``memory_analysis``) and per design; device peak bytes in use; process peak RSS.

    XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/bench_h100.py \
        --old-root /path/to/bench/fastsim3 --batches 1 2 8 32 --out bench_h100.json
"""

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time

T0 = time.perf_counter()
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def single(config, batch, reps, seed, old_root):
    if config == "old":
        sys.path.insert(0, old_root)
        import fastobj  # noqa: F401  (the Oct 17 core and its vendored engine)
    import jax
    import jax.numpy as jnp
    import numpy as np
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    from differometor_fast.utils import sigmoid_bounding

    row = dict(
        seed=seed, config=config, batch=batch, device=str(jax.devices()[0]), device_kind=jax.devices()[0].device_kind
    )
    t = time.perf_counter()
    prob = UIFOProblem(size=3, topology_seed=seed)
    if config == "old":
        fastobj.install_fast_core(prob, "root", carrier_refine=3, core_refine=2)
    elif config == "new":
        import differometor_fast as dff

        dff.patch_uifo_problem(prob)
        row["core_info"] = {k: v for k, v in prob._eval_core.info.items() if isinstance(v, (bool, int, str))}
        row["dff_path"] = os.path.dirname(dff.__file__)
    row["build_s"] = time.perf_counter() - t
    b = jnp.asarray(prob.bounds)
    f = jax.jit(
        jax.vmap(jax.value_and_grad(lambda z: prob.objective_function_aux(sigmoid_bounding(z, b)), has_aux=True))
    )
    z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (batch, prob.n_params)))
    try:
        t = time.perf_counter()
        compiled = f.lower(z).compile()
        mem = compiled.memory_analysis()
        jax.block_until_ready(compiled(z))
        row["first_call_s"] = time.perf_counter() - t
        row["startup_s"] = time.perf_counter() - T0
        row["temp_bytes"] = int(getattr(mem, "temp_size_in_bytes", -1)) if mem is not None else -1
        row["temp_bytes_per_design"] = row["temp_bytes"] / batch
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            jax.block_until_ready(compiled(z))
            ts.append(time.perf_counter() - t)
        row.update(median_s=statistics.median(ts), min_s=min(ts), evals_per_s=batch / statistics.median(ts))
        st = jax.devices()[0].memory_stats() or {}
        row["peak_bytes_in_use"] = int(st.get("peak_bytes_in_use", -1))
    except Exception as exc:  # noqa: BLE001  (OOM: recorded, as on Oct 17)
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    row["peak_rss_bytes"] = _rss()
    print("ROW " + json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["differometor", "old", "new"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 8, 32])
    ap.add_argument("--seed", type=int, default=1491006541)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--old-root", default="", help="the fastsim3 directory (fastobj.py, vendor/)")
    ap.add_argument("--out", default="bench_h100.json")
    ap.add_argument("--single", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.single:
        return single(a.single[0], int(a.single[1]), a.reps, a.seed, a.old_root)
    rows = []
    for batch in a.batches:
        for c in a.configs:
            env = dict(os.environ)
            if c == "old":  # the old core must not see this package
                env["PYTHONPATH"] = ""
            p = subprocess.run(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--seed",
                    str(a.seed),
                    "--reps",
                    str(a.reps),
                    "--old-root",
                    a.old_root,
                    "--single",
                    c,
                    str(batch),
                ],
                capture_output=True,
                text=True,
                env=env,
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
