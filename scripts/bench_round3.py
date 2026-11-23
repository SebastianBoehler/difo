"""Round-3 speed study: every engine variant through dfbench's objective path, plus a parity gate.

Stages (each optional, all on the current JAX backend):

1. parity  -- every variant vs the refined reference (differometor + 3 float64 refinement
              steps per dense solve) at the test protocol's points (rand0, rand1, edge0) of
              --parity-seeds.  Gate: loss <= 1e-12 and grad <= 1e-9 relative (bounded x) and
              equal feasibility at every point.  One jit(vmap(value_and_grad)) per variant
              and topology, applied one point at a time (batch-1 slices) so the reference fits a 40 GB GPU.
2. speed   -- each (variant, batch) in its own subprocess on --seed:
              jit(vmap(value_and_grad(objective_function_aux o sigmoid))) in z space;
              compile time, XLA temp bytes, median / min wall time, designs/s, device peak
              bytes, and a census of the optimised HLO (kernels in the entry computation,
              fusions overall, while loops, custom calls by target).
3. overhead -- dfbench ``Objective.vmap_value_and_grad_aux`` (logging on) vs the raw jitted
              function for the fastest passing variant and v1: optimiser-side cost per call.

Variants: "differometor", "v1" (the package default: carrier refine 3, core refine 2),
"v1-norefine" (core refine 0; not exact on weak topologies, an upper bound), "v1-dense"
(dense fallback), and the round-3 presets of ``differometor_fast._engine3.PRESETS``.

GPU (H100), whole study, ~1-2 h (add the private design file for the decisive gate):
    XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/bench_round3.py --out results_round3_gpu.json \
        --designs /path/to/designs.jsonl --design-per-topo 2
    # quicker: --variants v1 r3-inv r3-inv-root32 r3-root32 --batches 8 32 128
CPU evidence used in the README:
    python scripts/bench_round3.py --batches 1 8 --reps 3 --out results_round3_cpu.json
Results are written after every row (resumable: finished rows are skipped).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
TOL_LOSS, TOL_GRAD = 1e-12, 1e-9
PARITY_SEEDS = [1491006541, 42, 2026, 1428616627, 2140138500]  # 2140138500: largest pivot growth seen


# perf-footprint options on the v1 engine (docs/performance.md); v1 itself shares traces
FOOTPRINT = {
    "v1-noshare": dict(shared_traces=False),
    "v1-joint": dict(joint_entries=True),
    "r3-root96-joint": dict(engine="r3-root96", joint_entries=True),
}


def variants_all():
    from differometor_fast._engine3 import PRESETS

    return ["differometor", "v1", "v1-norefine", "v1-dense", *FOOTPRINT, *PRESETS]


def install(prob, variant):
    import differometor_fast as dff

    if variant == "differometor":
        return prob
    if variant == "v1":
        return dff.patch_uifo_problem(prob)
    if variant == "v1-norefine":
        return dff.patch_uifo_problem(prob, core_refine=0)
    if variant == "v1-dense":
        return dff.patch_uifo_problem(prob, "dense")
    if variant in FOOTPRINT:
        return dff.patch_uifo_problem(prob, **FOOTPRINT[variant])
    return dff.patch_uifo_problem(prob, engine=variant)


def vg_fn(prob):
    import jax
    import jax.numpy as jnp

    from differometor_fast.utils import sigmoid_bounding

    b = jnp.asarray(prob.bounds)
    return jax.jit(
        jax.vmap(jax.value_and_grad(lambda z: prob.objective_function_aux(sigmoid_bounding(z, b)), has_aux=True))
    )


def hlo_census(compiled):
    try:
        txt = compiled.as_text()
    except Exception as exc:  # noqa: BLE001
        return dict(error=str(exc)[:200])
    entry = txt[txt.index("ENTRY") :]
    entry = entry[: entry.index("\n}")]
    kinds = collections.Counter(m.group(1) for m in re.finditer(r" = [^ ]+ ([a-z\-]+)\(", entry))
    skip = ("parameter", "constant", "get-tuple-element", "tuple", "bitcast")
    return dict(
        entry_kernels=sum(v for k, v in kinds.items() if k not in skip),
        entry_top=dict(kinds.most_common(6)),
        fusions_total=len(re.findall(r" fusion\(", txt)),
        while_total=len(re.findall(r" while\(", txt)),
        custom_targets=dict(collections.Counter(re.findall(r'custom_call_target="([^"]+)"', txt))),
        hlo_lines=txt.count("\n"),
    )


# ------------------------------------------------------------------ parity
def parity_points(seed, prob, n_rand=2, n_edge=1):
    import numpy as np

    rng = np.random.default_rng(seed % 2**32)
    zs = {f"rand{k}": rng.normal(0, 2, prob.n_params) for k in range(n_rand)}
    for k in range(n_edge):
        z = rng.normal(0, 2, prob.n_params)
        m = rng.random(prob.n_params) < 0.5
        z[m] = rng.choice([-1, 1], m.sum()) * rng.uniform(15, 27, m.sum())
        zs[f"edge{k}"] = z
    return zs


def _per_point(fn, xs):
    """``fn(xs)`` one row at a time (a batch-1 slice through the same vmapped jit), stacked on the host.

    The refined differometor reference needs ~4 GiB per point; batched over the 3 test points plus
    6 designs it needed 37.7 GiB and did not fit a 40 GB A100.  At the weak designs the reference
    itself moves by ~1e-11 between batch shapes (the conditioning-floor scale), so the reference and
    every candidate are evaluated at the same shape: batch 1, the optimiser's own regime."""
    import jax
    import numpy as np

    rows = [jax.device_get(fn(xs[i : i + 1])) for i in range(xs.shape[0])]
    return jax.tree.map(lambda *a: np.concatenate(a), *rows)


def parity_topology(seed, variants, designs=()):
    """{variant: {"passed", "loss_rel", "grad_rel", ...}} for one topology.  ``designs``: bounded
    design vectors (dicts with "task", "best_bounded"); they are gated like the round-2 GPU parity,
    at max(tolerance, 10x the conditioning floor = refin at x * (1 +- eps))."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    from differometor_fast import reference as R
    from differometor_fast.utils import sigmoid_bounding

    base = UIFOProblem(size=3, topology_seed=seed)
    zs = parity_points(seed, base)
    xl = [np.asarray(sigmoid_bounding(jnp.asarray(z), jnp.asarray(base.bounds))) for z in zs.values()]
    tags = list(zs) + [f"design:{d['task']}" for d in designs]
    xl += [np.asarray(d["best_bounded"], float) for d in designs]
    xs = jnp.asarray(np.stack(xl))
    ref = jax.jit(jax.vmap(jax.value_and_grad(R.objective_x(base, R.refined_eval_core(base)), has_aux=True)))
    (lr, ar), gr = _per_point(ref, xs)
    tol_l, tol_g = np.full(len(tags), TOL_LOSS), np.full(len(tags), TOL_GRAD)
    if designs:  # conditioning floor: a 1-ulp relative input perturbation
        sgn = np.random.default_rng(seed % 2**32).choice([-1.0, 1.0], xs.shape)
        (lp, _), gp = _per_point(ref, xs * (1 + sgn * np.finfo(float).eps))
        fl = np.abs(lp - lr) / np.abs(lr)
        fg = np.linalg.norm(gp - gr, axis=-1) / np.linalg.norm(gr, axis=-1)
        d0 = len(zs)
        tol_l[d0:] = np.maximum(TOL_LOSS, 10 * fl[d0:])
        tol_g[d0:] = np.maximum(TOL_GRAD, 10 * fg[d0:])
    out = {}
    for v in variants:
        if v == "differometor":
            core = R.differometor_eval_core(base)
        else:
            import differometor_fast as dff

            kw = dict(v1={}, **{"v1-norefine": dict(core_refine=0), "v1-dense": dict(kind="dense")}, **FOOTPRINT).get(v)
            core = dff.make_eval_core(base, **kw) if kw is not None else dff.make_eval_core(base, engine=v)
        f = jax.jit(jax.vmap(jax.value_and_grad(R.objective_x(base, core), has_aux=True)))
        t = time.perf_counter()
        try:
            (lf, af), gf = _per_point(f, xs)
        except Exception as exc:  # noqa: BLE001
            out[v] = dict(error=f"{type(exc).__name__}: {str(exc)[:300]}", passed=False)
            continue
        ct = time.perf_counter() - t
        lrel = np.abs(lf - lr) / np.abs(lr)
        grel = np.linalg.norm(gf - gr, axis=-1) / np.linalg.norm(gr, axis=-1)
        feq = bool(np.array_equal(np.asarray(af["is_feasible"]), np.asarray(ar["is_feasible"])))
        fin = bool(np.all(np.isfinite(lf)) and np.all(np.isfinite(gf)))
        out[v] = dict(
            passed=bool(fin and feq and np.all(lrel <= tol_l) and np.all(grel <= tol_g)),
            loss_rel=dict(zip(tags, map(float, lrel))),
            grad_rel=dict(zip(tags, map(float, grel))),
            tol_loss=dict(zip(tags, map(float, tol_l))),
            tol_grad=dict(zip(tags, map(float, tol_g))),
            feasible_equal=feq,
            finite=fin,
            first_call_s=ct,
        )
        print(
            json.dumps(
                dict(
                    stage="parity",
                    seed=seed,
                    variant=v,
                    passed=out[v]["passed"],
                    loss_max=float(lrel.max()),
                    grad_max=float(grel.max()),
                )
            ),
            flush=True,
        )
    return out


# ------------------------------------------------------------------ speed (one subprocess per row)
def speed_single(seed, variant, batch, reps, trace_dir=""):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    prob = install(UIFOProblem(size=3, topology_seed=seed), variant)
    f = vg_fn(prob)
    z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (batch, prob.n_params)))
    row = dict(
        stage="speed",
        seed=seed,
        variant=variant,
        batch=batch,
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
    )
    try:
        t = time.perf_counter()
        lowered = f.lower(z)
        row["trace_s"] = time.perf_counter() - t
        t = time.perf_counter()
        compiled = lowered.compile()
        row["compile_s"] = time.perf_counter() - t
        mem = compiled.memory_analysis()
        row["temp_bytes"] = int(getattr(mem, "temp_size_in_bytes", -1)) if mem is not None else -1
        row["census"] = hlo_census(compiled)
        jax.block_until_ready(compiled(z))
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            jax.block_until_ready(compiled(z))
            ts.append(time.perf_counter() - t)
        row.update(median_s=statistics.median(ts), min_s=min(ts), designs_per_s=batch / statistics.median(ts))
        if trace_dir:  # one profiled call per row: open with TensorBoard / Perfetto (kernel count and timeline)
            with jax.profiler.trace(os.path.join(trace_dir, f"{variant}_b{batch}")):
                jax.block_until_ready(compiled(z))
        st = jax.devices()[0].memory_stats() or {}
        row["peak_bytes_in_use"] = int(st.get("peak_bytes_in_use", -1))
    except Exception as exc:  # noqa: BLE001  (OOM etc.)
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    print("ROW " + json.dumps(row), flush=True)


def overhead_single(seed, variant, batch, reps):
    """Objective.vmap_value_and_grad_aux (logging on) vs the raw jitted function."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from dfbench import Objective
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    prob = install(UIFOProblem(size=3, topology_seed=seed), variant)
    obj = Objective(prob, max_time=None, verbose=0)
    z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (batch, prob.n_params)))
    obj.warmup_vmap_value_and_grad_aux(batch_size=batch)
    obj.start_logging()
    raw = vg_fn(prob)
    jax.block_until_ready(raw(z))
    t_raw, t_obj = [], []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(raw(z))
        t_raw.append(time.perf_counter() - t)  # noqa: E702
        t = time.perf_counter()
        jax.block_until_ready(obj.vmap_value_and_grad_aux(z))
        t_obj.append(time.perf_counter() - t)  # noqa: E702
    row = dict(
        stage="overhead",
        seed=seed,
        variant=variant,
        batch=batch,
        raw_s=statistics.median(t_raw),
        objective_s=statistics.median(t_obj),
    )
    row["overhead_s"] = row["objective_s"] - row["raw_s"]
    print("ROW " + json.dumps(row), flush=True)


# ------------------------------------------------------------------ latency (batch 1/2: fixed per-call cost)
XLA_SETS = {  # named XLA_FLAGS for the latency stage (GPU flags; harmless on CPU)
    "default": None,
    "cmdbuf": "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE "
    "--xla_gpu_graph_min_graph_size=1",
    "nocmdbuf": "--xla_gpu_enable_command_buffer=",
}


def _timeit(fn, args, reps):
    import jax

    jax.block_until_ready(fn(*args))
    jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t)
    ts.sort()
    return dict(median_ms=1e3 * statistics.median(ts), min_ms=1e3 * ts[0], p90_ms=1e3 * ts[int(0.9 * (len(ts) - 1))])


def _reduce(tree):
    import jax
    import jax.numpy as jnp

    leaves = [l for l in jax.tree_util.tree_leaves(tree) if jnp.issubdtype(l.dtype, jnp.inexact)]
    return sum(jnp.sum(jnp.abs(l)) for l in leaves)


def stage_fns(prob, variant):
    """Per-design z -> scalar functions for the cumulative pipeline stages of one engine:
    setup (carrier + signal + Schur values, 3 setups), +factor, forward (full loss), value_and_grad."""
    import jax
    import jax.numpy as jnp

    from differometor_fast import _engine as E1
    from differometor_fast import _engine3 as E3
    from differometor_fast.utils import sigmoid_bounding

    b = jnp.asarray(prob.bounds)
    arrays = [dict(prob._q_arrays), dict(prob._ampl_arrays), dict(prob._freq_arrays)]
    fns = {}
    # footprint variants: the stage split is that of their base engine (per-setup entries)
    variant = FOOTPRINT.get(variant, {}).get("engine", "v1") if variant in FOOTPRINT else variant
    if variant != "differometor":
        if variant.startswith("v1"):
            kind = "dense" if variant == "v1-dense" else "root"
            cr = 0 if variant == "v1-norefine" else E1.CORE_REFINE
            setup = lambda a, x: E1.setup_state(a, x, kind, E1.CARRIER_REFINE, cr)  # noqa: E731
            factor = E1.factor
        else:
            cfg = E3.get_config(variant)
            setup = lambda a, x: E3.setup_state(a, x, cfg)  # noqa: E731
            factor = E3.factor

        def f_setup(z):
            x = sigmoid_bounding(z, b)
            sts = [setup(a, x) for a in arrays]
            return sum(_reduce((st["s"], st["b"], st["carrier"])) for st in sts)

        def f_factor(z):
            x = sigmoid_bounding(z, b)
            sts = [setup(a, x) for a in arrays]
            return sum(_reduce((st["s"], st["b"], st["carrier"])) for st in sts) + sum(
                _reduce(factor(st)) for st in sts[:2]
            )

        fns["setup"], fns["factor"] = f_setup, f_factor
    fns["forward"] = lambda z: prob.objective_function_aux(sigmoid_bounding(z, b))[0]
    fns["value_and_grad"] = jax.value_and_grad(
        lambda z: prob.objective_function_aux(sigmoid_bounding(z, b)), has_aux=True
    )
    return {k: jax.jit(jax.vmap(f)) for k, f in fns.items()}


def launch_probe(reps, batch=2, sizes=(64, 256, 1024)):
    """Per-kernel launch latency: chains of n dependent sorts (2 unfusable kernels each)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    def chain(n):
        def f(x):
            for _ in range(n):
                x = jnp.sort(x * 1.0000001 + 1e-3, axis=-1)
            return x

        return jax.jit(f)

    x = jnp.ones((batch, 8))
    pts = []
    for n in sizes:
        c = chain(n).lower(x).compile()
        k = hlo_census(c).get("entry_kernels", 2 * n)
        pts.append((k, _timeit(c, (x,), reps)["median_ms"]))
    slope, icpt = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    return dict(points=pts, us_per_kernel=1e3 * slope, empty_call_ms=icpt)


def latency_single(seed, variant, batches, reps, xla_set):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    prob = install(UIFOProblem(size=3, topology_seed=seed), variant)
    row = dict(
        stage="latency",
        seed=seed,
        variant=variant,
        xla_set=xla_set,
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
        batches={},
        stages={},
    )
    try:
        f = vg_fn(prob)
        for bsz in batches:
            z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (bsz, prob.n_params)))
            t = time.perf_counter()
            c = f.lower(z).compile()
            r = dict(compile_s=time.perf_counter() - t, census=hlo_census(c), **_timeit(c, (z,), reps))
            row["batches"][str(bsz)] = r
        b_, m_ = [int(k) for k in row["batches"]], [v["median_ms"] for v in row["batches"].values()]
        if len(b_) > 1:  # fixed cost from the two smallest batches (CPU time is superlinear in batch)
            (b0, m0), (b1, m1) = sorted(zip(b_, m_))[:2]
            slope = (m1 - m0) / (b1 - b0)
            row["fit"] = dict(fixed_ms=float(m0 - slope * b0), ms_per_design=float(slope), from_batches=[b0, b1])
        for name, fn in stage_fns(prob, variant).items():
            for bsz in [b for b in batches if b <= 2]:
                z = jnp.asarray(np.random.default_rng(0).normal(0, 2, (bsz, prob.n_params)))
                c = fn.lower(z).compile()
                row["stages"][f"{name}@{bsz}"] = dict(
                    entry_kernels=hlo_census(c).get("entry_kernels"), **_timeit(c, (z,), reps)
                )
        row["launch"] = launch_probe(reps)
        lk = row["launch"]["us_per_kernel"] * 1e-3
        for bsz, r in row["batches"].items():  # launch-bound estimate: kernels x per-kernel latency
            r["launch_est_ms"] = r["census"].get("entry_kernels", 0) * lk
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    print("ROW " + json.dumps(row), flush=True)


def wrapper_single(seed, variant, batches, reps, save):
    """Where the per-call time goes around the jitted core: raw jit(vmap(value_and_grad)) vs
    dfbench's own vmap(jit(...)) function (no logging) vs the full Objective method (logging)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from dfbench import Objective
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    from differometor_fast.utils import sigmoid_bounding

    prob = install(UIFOProblem(size=3, topology_seed=seed), variant)
    kw = dict(max_time=None, verbose=0)
    if save:
        kw["save"] = save
    obj = Objective(prob, **kw)
    for bsz in batches:
        obj.warmup_vmap_value_and_grad_aux(batch_size=bsz)
        obj.warmup_vmap_value_and_grad(batch_size=bsz)
    obj.warmup_value_and_grad()
    obj.start_logging()
    raw = vg_fn(prob)
    bnd = jnp.asarray(prob.bounds)
    raw1 = jax.jit(jax.value_and_grad(lambda z: prob.objective_function_aux(sigmoid_bounding(z, bnd)), has_aux=True))
    row = dict(stage="wrapper", seed=seed, variant=variant, save=save, backend=jax.default_backend(), batches={})
    for bsz in batches:
        z = jnp.asarray(np.random.default_rng(1).normal(0, 2, (bsz, prob.n_params)))
        r = dict(
            raw_jit=_timeit(raw, (z,), reps),
            dfbench_fn_no_logging=_timeit(obj._vmap_value_and_grad_aux_func, (z,), reps),
            objective_vmap_value_and_grad_aux=_timeit(obj.vmap_value_and_grad_aux, (z,), reps),
            objective_vmap_value_and_grad=_timeit(obj.vmap_value_and_grad, (z,), reps),
        )
        r["eager_vmap_ms"] = r["dfbench_fn_no_logging"]["median_ms"] - r["raw_jit"]["median_ms"]
        r["logging_ms"] = r["objective_vmap_value_and_grad_aux"]["median_ms"] - r["dfbench_fn_no_logging"]["median_ms"]
        row["batches"][str(bsz)] = r
    # same Objective with dfbench's batched methods compiled as jit(vmap(f))
    from differometor_fast import jit_objective_vmaps

    jit_objective_vmaps(obj)
    for bsz in batches:
        z = jnp.asarray(np.random.default_rng(1).normal(0, 2, (bsz, prob.n_params)))
        r = row["batches"][str(bsz)]
        r["objective_jit_vmaps"] = _timeit(obj.vmap_value_and_grad_aux, (z,), reps)
        r["jit_vmaps_saves_ms"] = (
            r["objective_vmap_value_and_grad_aux"]["median_ms"] - r["objective_jit_vmaps"]["median_ms"]
        )
    z1 = jnp.asarray(np.random.default_rng(2).normal(0, 2, prob.n_params))
    row["single"] = dict(
        raw_jit=_timeit(raw1, (z1,), reps), objective_value_and_grad=_timeit(obj.value_and_grad, (z1,), reps)
    )
    print("ROW " + json.dumps(row), flush=True)


def run_sub(args, *extra, env=None):
    trace = ["--trace", args.trace] if args.trace else []
    p = subprocess.run(
        [sys.executable, os.path.abspath(__file__), *extra, "--seed", str(args.seed), "--reps", str(args.reps), *trace],
        capture_output=True,
        text=True,
        env=env,
    )
    ln = [x for x in p.stdout.splitlines() if x.startswith("ROW ")]
    return json.loads(ln[-1][4:]) if ln else dict(error=(p.stderr or p.stdout)[-800:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=None, help="default: all")
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 32, 64, 128])
    ap.add_argument("--seed", type=int, default=1491006541)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--parity-seeds", type=int, nargs="*", default=PARITY_SEEDS)
    ap.add_argument(
        "--stages", nargs="+", default=["parity", "speed", "overhead"], help="parity speed overhead latency wrapper"
    )
    ap.add_argument(
        "--designs",
        default="",
        help="optional JSONL of design points (topology_seed, task, best_bounded); "
        "their topologies are added to the parity stage (keep this file private)",
    )
    ap.add_argument("--design-per-topo", type=int, default=0, help="at most k designs per topology (<=0: all)")
    ap.add_argument("--gate", action="store_true", help="benchmark only variants that pass parity")
    ap.add_argument("--out", default="results_round3.json")
    ap.add_argument("--latency-batches", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--latency-reps", type=int, default=30)
    ap.add_argument(
        "--xla-sets", nargs="+", default=["default"], help=f"latency stage XLA_FLAGS sets: {sorted(XLA_SETS)}"
    )
    ap.add_argument("--objective-save", nargs="*", default=None, help="Objective save tokens for the wrapper stage")
    ap.add_argument("--trace", default="", help="directory for one jax.profiler trace per speed row")
    ap.add_argument("--single", nargs=3, help=argparse.SUPPRESS)
    ap.add_argument("--xla-set", default="default", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.single:
        if a.single[0] == "speed":
            return speed_single(a.seed, a.single[1], int(a.single[2]), a.reps, a.trace)
        if a.single[0] == "latency":
            return latency_single(a.seed, a.single[1], a.latency_batches, a.latency_reps, a.xla_set)
        if a.single[0] == "wrapper":
            return wrapper_single(
                a.seed,
                a.single[1],
                [b for b in a.latency_batches if b <= 2] or [1, 2],
                a.latency_reps,
                a.objective_save,
            )
        return overhead_single(a.seed, a.single[1], int(a.single[2]), a.reps)
    import jax

    variants = a.variants or variants_all()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res.setdefault("backend", jax.default_backend())
    res.setdefault("devices", [str(d) for d in jax.devices()])
    res.setdefault("parity", {})
    res.setdefault("speed", [])
    res.setdefault("overhead", [])
    res.setdefault("latency", [])
    res.setdefault("wrapper", [])

    def save():
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)

    designs = collections.defaultdict(list)
    if a.designs:
        for line in open(a.designs):
            if line.strip():
                d = json.loads(line)
                designs[int(d["topology_seed"])].append(d)
        if a.design_per_topo > 0:
            designs = {t: sorted(v, key=lambda d: d.get("best", 0.0))[: a.design_per_topo] for t, v in designs.items()}
    seeds = list(dict.fromkeys([*a.parity_seeds, *sorted(designs)]))
    if "parity" in a.stages:
        for seed in seeds:
            todo = [v for v in variants if v != "differometor" and v not in res["parity"].get(str(seed), {})]
            if todo:
                res["parity"].setdefault(str(seed), {}).update(parity_topology(seed, todo, designs.get(seed, ())))
                save()
        seen = dict.fromkeys(v for per in res["parity"].values() for v in per)
        res["parity_pass"] = {
            v: all(per.get(v, {}).get("passed", False) for per in res["parity"].values()) for v in seen
        }
        save()
        print(json.dumps(dict(parity_pass=res["parity_pass"])), flush=True)
    passing = res.get("parity_pass", {})
    bench_variants = [v for v in variants if not a.gate or v == "differometor" or passing.get(v)]
    if "speed" in a.stages:
        done = {(r["variant"], r["batch"]) for r in res["speed"] if "error" not in r}
        for batch in a.batches:
            for v in bench_variants:
                if (v, batch) in done:
                    continue
                row = run_sub(a, "--single", "speed", v, str(batch))
                row.setdefault("variant", v)
                row.setdefault("batch", batch)
                res["speed"] = [r for r in res["speed"] if (r.get("variant"), r.get("batch")) != (v, batch)] + [row]
                save()
                print(
                    json.dumps(
                        {
                            k: row.get(k)
                            for k in ("variant", "batch", "designs_per_s", "compile_s", "temp_bytes", "error")
                        }
                    ),
                    flush=True,
                )
    if "overhead" in a.stages:
        ok = [
            r
            for r in res["speed"]
            if "designs_per_s" in r and passing.get(r["variant"]) and r["variant"] != "v1-norefine"
        ]
        best = max(ok, key=lambda r: r["designs_per_s"])["variant"] if ok else "v1"
        for v in dict.fromkeys(["v1", best]):
            for batch in (8, 32):
                res["overhead"].append(run_sub(a, "--single", "overhead", v, str(batch)))
                save()
                print(json.dumps(res["overhead"][-1]), flush=True)
    lat_args = ["--latency-batches", *map(str, a.latency_batches), "--latency-reps", str(a.latency_reps)]
    if "latency" in a.stages:
        done = {(r.get("variant"), r.get("xla_set")) for r in res["latency"] if "error" not in r}
        for xs in a.xla_sets:
            env = dict(os.environ)
            if XLA_SETS[xs]:
                env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + XLA_SETS[xs]).strip()
            for v in bench_variants:
                if (v, xs) in done:
                    continue
                row = run_sub(a, "--single", "latency", v, "0", *lat_args, "--xla-set", xs, env=env)
                row.setdefault("variant", v)
                row.setdefault("xla_set", xs)
                res["latency"] = [r for r in res["latency"] if (r.get("variant"), r.get("xla_set")) != (v, xs)] + [row]
                save()
                print(
                    json.dumps(
                        dict(
                            variant=v,
                            xla_set=xs,
                            fit=row.get("fit"),
                            error=row.get("error"),
                            ms={b: r["median_ms"] for b, r in row.get("batches", {}).items()},
                        )
                    ),
                    flush=True,
                )
    if "wrapper" in a.stages:
        sv = ["--objective-save", *a.objective_save] if a.objective_save else []
        for v in dict.fromkeys(
            ["v1", *[v for v in bench_variants if v != "differometor"]][:3]
            if not a.variants
            else [v for v in bench_variants if v != "differometor"]
        ):
            row = run_sub(a, "--single", "wrapper", v, "0", *lat_args, *sv)
            res["wrapper"].append(row)
            save()
            print(
                json.dumps(
                    dict(
                        variant=v,
                        error=row.get("error"),
                        **{
                            b: dict(
                                raw=r["raw_jit"]["median_ms"],
                                eager_vmap=r["eager_vmap_ms"],
                                logging=r["logging_ms"],
                                jit_vmaps=r["objective_jit_vmaps"]["median_ms"],
                            )
                            for b, r in row.get("batches", {}).items()
                        },
                    )
                ),
                flush=True,
            )
    save()


if __name__ == "__main__":
    main()
