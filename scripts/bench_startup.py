"""Footprint benchmark: what a laptop user waits for and how much memory it takes.

Each (option set, mode, batch) runs in a fresh subprocess and records, per phase, the
wall and process-CPU seconds: import, problem build (dfbench UIFOProblem, incl. the
Voyager reference simulation), patch (fast core, incl. the share-core guard), trace,
lower, compile, first call (with the peak RSS after each); then the steady per-call latency (median / min over reps,
wall and CPU), the XLA temporary memory (memory_analysis) and the process peak RSS.
CPU seconds are reported next to wall seconds because shared machines inflate wall time.

    python scripts/bench_startup.py --modes value vg --batches 1 8 \
        --options default noshare cache --runs 2 --out results_startup.json

options (comma-combinable, e.g. ``cache,noshare``):
  default   the package defaults (trace sharing on, no persistent caches)
  noshare   trace sharing off (``set_shared_traces(False)``; the pre-perf-footprint trace)
  joint     joint component evaluation across setups (``set_joint_entries(True)``)
  cache     ``enable_startup_caches(--cache-dir)``: persistent XLA cache + reference memo
  xla1      XLA_FLAGS single-threaded CPU (--xla_cpu_multi_thread_eigen=false
            intra_op_parallelism_threads=1)
  O0        XLA_FLAGS --xla_backend_optimization_level=0 (cheaper LLVM codegen)
  nollvm    XLA_FLAGS --xla_llvm_disable_expensive_passes=true
  objective dfbench Objective(jit_vmaps=True).vmap_value(_and_grad)_aux instead of raw jit
--runs 2 runs every point twice with the same cache directory (cold, then warm).
"""

import argparse
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

XLA_OPTS = {
    "xla1": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    "O0": "--xla_backend_optimization_level=0",
    "nollvm": "--xla_llvm_disable_expensive_passes=true",
}


def _rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024  # bytes on macOS, KiB on Linux


def _clock(rows, name, fn):
    c, w = time.process_time(), time.perf_counter()
    out = fn()
    rows[name] = dict(wall=time.perf_counter() - w, cpu=time.process_time() - c, peak_rss=_rss())
    return out


def _sha(tree):
    import hashlib

    import jax
    import numpy as np

    h = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(jax.device_get(tree)):
        h.update(np.ascontiguousarray(leaf).tobytes())
    return h.hexdigest()[:16]


def single(opts, mode, batch, reps, seed, grid, cache_dir):
    ph = {}
    c0, w0 = time.process_time(), time.perf_counter()
    import jax
    import jax.numpy as jnp
    import numpy as np

    import differometor_fast as dff
    from differometor_fast.utils import sigmoid_bounding

    ph["import"] = dict(wall=time.perf_counter() - w0, cpu=time.process_time() - c0, peak_rss=_rss())
    if "noshare" in opts:
        dff.set_shared_traces(False)
    if "joint" in opts:
        dff.set_joint_entries(True)
    if "cache" in opts:
        dff.enable_startup_caches(cache_dir)
    kw = {}
    prob = _clock(ph, "build", lambda: dff.make_uifo_problem(grid, size=3, topology_seed=seed))
    _clock(ph, "patch", lambda: dff.patch_uifo_problem(prob, "root", **kw))
    z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (batch, prob.n_params)))
    if "objective" in opts:
        from dfbench import Objective

        obj = dff.jit_objective_vmaps(Objective(prob, max_time=1e9, verbose=0))
        call = obj.vmap_value_and_grad_aux if mode == "vg" else obj.vmap_value_aux
        out = _clock(ph, "first_call", lambda: jax.block_until_ready(call(z)))
        temp = -1
    else:
        b = jnp.asarray(prob.bounds)
        g = lambda v: prob.objective_function_aux(sigmoid_bounding(v, b))  # noqa: E731
        f = jax.jit(jax.vmap(jax.value_and_grad(g, has_aux=True) if mode == "vg" else g))
        tr = _clock(ph, "trace", lambda: f.trace(z))
        lo = _clock(ph, "lower", tr.lower)
        call = _clock(ph, "compile", lo.compile)
        mem = call.memory_analysis()
        temp = int(getattr(mem, "temp_size_in_bytes", -1)) if mem is not None else -1
        out = _clock(ph, "first_call", lambda: jax.block_until_ready(call(z)))
    walls, cpus = [], []
    for _ in range(reps):
        c, w = time.process_time(), time.perf_counter()
        jax.block_until_ready(call(z))
        walls.append(time.perf_counter() - w)
        cpus.append(time.process_time() - c)
    startup = dict(wall=sum(p["wall"] for p in ph.values()), cpu=sum(p["cpu"] for p in ph.values()))
    rss = _rss()
    row = dict(
        opts=",".join(sorted(opts)),
        mode=mode,
        batch=batch,
        seed=seed,
        grid=grid,
        device=str(jax.devices()[0]),
        phases=ph,
        startup=startup,
        temp_bytes=temp,
        peak_rss_bytes=int(rss),
        call_ms_median=1e3 * statistics.median(walls),
        call_ms_min=1e3 * min(walls),
        call_cpu_ms_median=1e3 * statistics.median(cpus),
        designs_per_s=batch / statistics.median(walls),
        load=os.getloadavg()[0],
        out_sha=_sha(out),
    )
    print("ROW " + json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1491006541)
    ap.add_argument("--grid", default="dfbench:broadband")
    ap.add_argument("--modes", nargs="+", default=["value", "vg"], choices=["value", "vg"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--options", nargs="+", default=["noshare", "default", "cache"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--runs", type=int, default=1, help="repeat each point (cold, warm, ...)")
    ap.add_argument("--cache-dir", default=None, help="default: a fresh temporary directory per option set")
    ap.add_argument("--out", default="results_startup.json")
    ap.add_argument("--platform", default="cpu", help="JAX_PLATFORMS for the workers ('' = JAX's choice)")
    ap.add_argument("--single", nargs=4, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.single:
        opts, mode, batch, cdir = a.single
        return single(set(opts.split(",")), mode, int(batch), a.reps, a.seed, a.grid, cdir)
    rows = []
    for opt in a.options:
        opts = set(opt.split(","))
        env = dict(os.environ)
        env.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "dff-mpl"))
        if a.platform:
            env["JAX_PLATFORMS"] = a.platform
        for name in sorted(opts & set(XLA_OPTS)):
            env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + XLA_OPTS[name]).strip()
        cdir = a.cache_dir or tempfile.mkdtemp(prefix="dff-cache-")
        for mode in a.modes:
            for batch in a.batches:
                for run in range(a.runs):
                    cmd = [
                        sys.executable,
                        os.path.abspath(__file__),
                        "--seed",
                        str(a.seed),
                        "--grid",
                        a.grid,
                        "--reps",
                        str(a.reps),
                        "--single",
                        opt,
                        mode,
                        str(batch),
                        cdir,
                    ]
                    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
                    ln = [x for x in p.stdout.splitlines() if x.startswith("ROW ")]
                    row = (
                        json.loads(ln[-1][4:])
                        if ln
                        else dict(opts=opt, mode=mode, batch=batch, error=(p.stderr or p.stdout)[-800:])
                    )
                    row["run"] = run
                    rows.append(row)
                    print(
                        json.dumps(
                            {
                                k: row.get(k)
                                for k in (
                                    "opts",
                                    "mode",
                                    "batch",
                                    "run",
                                    "startup",
                                    "call_ms_median",
                                    "temp_bytes",
                                    "peak_rss_bytes",
                                    "out_sha",
                                    "error",
                                )
                            }
                        ),
                        flush=True,
                    )
                    with open(a.out, "w") as fh:
                        json.dump(rows, fh, indent=1)
        if a.cache_dir is None:
            shutil.rmtree(cdir, ignore_errors=True)


if __name__ == "__main__":
    main()
