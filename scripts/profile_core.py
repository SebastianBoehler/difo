"""Where one call's time and memory go: a phase-attributed profile of the fast core.

Each (variant, mode, batch, size, n_frequencies) row runs in its own subprocess and records:
lower and compile seconds, XLA memory analysis (temp / argument / output / generated code),
the entry-kernel census, per-call latency (median / min over --reps), process peak RSS,
device peak bytes, and one profiled call (``jax.profiler``, averaged over --trace-calls)
whose kernels are attributed to solver phases.

Attribution: the engine functions are wrapped in ``jax.named_scope("difo_<phase>")`` by
monkeypatching (``instrument``; the package itself is untouched and the arithmetic is the
same), every traced kernel's ``hlo_op`` is looked up in the optimised HLO, and its
``op_name`` metadata gives the phase.  Phases:

  entries   component evaluation (carrier, signal and noise entries of all setups)
  carrier   carrier assembly, dense LU and its refinement (incl. implicit-diff transposes)
  signal    signal-matrix assembly (carrier scaling, sideband conjugation)
  schur     Schur values s, u and the right-hand side b
  factor    sparse LU of S (level passes and the dense root LU)
  trisolve  level-scheduled triangular solves (all core solves and their transposes)
  refine    residual mat-vecs b - S x of the refinement steps
  rhs       Schur right-hand sides and expansions (b_K - A_KE b_E, x_E = b_E - A_EK x_K)
  noise     detector selections, noise-source assembly and the covariance reduction
  other     sensitivities, powers, loss / penalty, bounding and the vmap/grad glue

Kernel fusion merges ops across scopes; a fusion counts toward the phase of its root op.
On CPU the thunks may overlap, so the summed kernel time can exceed the wall time.

    python scripts/profile_core.py --variants v1 v1-joint differometor --modes vg value \
        --batches 1 2 8 16 32 --out profile_cpu.json
"""

from __future__ import annotations

import argparse
import collections
import functools
import glob
import gzip
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
PHASES = ("entries", "carrier", "signal", "schur", "factor", "trisolve", "refine", "rhs", "noise", "other")
VARIANTS = {
    "v1": {},
    "v1-joint": dict(joint_entries=True),
    "v1-dense": dict(kind="dense"),
    "v1-noshare": dict(shared_traces=False),
    "r3-root96": dict(engine="r3-root96"),
    "v1-scatter": dict(level_mode="scatter"),
    "v1-elementwise": dict(level_mode="elementwise"),
}
# "v1" is the package default at run time (rows record the core's info).


def _rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


# ------------------------------------------------------------------ instrumentation
def _scoped(name, fn):
    import jax

    @functools.wraps(fn)
    def wrapper(*a, **k):
        with jax.named_scope("difo_" + name):
            return fn(*a, **k)

    return wrapper


def instrument():
    """Wrap the engine stages in named scopes (same arithmetic, only HLO metadata changes)."""
    import jax

    from difo import _compensated_jax as CJ
    from difo import _engine as E
    from difo import _engine3 as E3
    from difo import _entries as EN
    from difo import _joint as J
    from difo import _schur as SC

    def refined(sol, steps):
        def solve(matvec, b):
            with jax.named_scope("difo_trisolve"):
                x = sol(b)
            for _ in range(steps):
                with jax.named_scope("difo_refine"):
                    r = b - matvec(x)
                with jax.named_scope("difo_trisolve"):
                    x = x + sol(r)
            return x

        return solve

    def cj_refined(sol, residual, *args, **kwargs):
        base = orig_cj_refined(
            lambda rhs: _scoped_call("trisolve", sol, rhs),
            lambda *ra, **rk: _scoped_call("refine", residual, *ra, **rk),
            *args,
            **kwargs,
        )
        return base

    def _scoped_call(phase, fn, *a, **k):
        with jax.named_scope("difo_" + phase):
            return fn(*a, **k)

    orig_cj_refined = CJ.refined
    CJ.refined = cj_refined

    for mod in (E, E3):
        for name, phase in (
            ("carrier_solve", "carrier"),
            ("signal_finish", "signal"),
            ("make_state", "schur"),
            ("factor", "factor"),
            ("selections", "noise"),
            ("solve_signal_and_noise", "noise"),
            ("solve_signals_shared", "noise"),
        ):
            if hasattr(mod, name):
                setattr(mod, name, _scoped(phase, getattr(mod, name)))
        if hasattr(mod, "_refined"):
            mod._refined = refined
        if hasattr(mod, "eval_entries"):
            mod.eval_entries = _scoped("entries", mod.eval_entries)
    J.eval_entries_many = _scoped("entries", EN.eval_entries_many)
    for name in ("rhs_core", "expand", "rhs_core_h", "expand_h"):
        setattr(SC, name, _scoped("rhs", getattr(SC, name)))


def classify(op_name):
    tags = re.findall(r"difo_([a-z]+)", op_name or "")
    if not tags:
        return "other"
    if "entries" in tags:
        return "entries"
    if "carrier" in tags:
        return "carrier"
    return tags[-1]


def op_names(hlo_text):
    """hlo instruction name -> op_name metadata of the optimised HLO."""
    pat = r"^\s*(?:ROOT )?%?([\w.\-]+) = [^\n]*?metadata=\{[^}]*op_name=\"([^\"]*)\""
    return {m.group(1): m.group(2) for m in re.finditer(pat, hlo_text, re.M)}


# ------------------------------------------------------------------ one row
def build(seed, variant, size, nfreq):
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    import difo

    prob = UIFOProblem(size=size, topology_seed=seed, n_frequencies=nfreq)
    if variant == "differometor":
        return prob
    unverified = size != 3 or nfreq != 50
    return difo.patch_uifo_problem(prob, allow_unverified=unverified, **VARIANTS[variant])


def parse_trace(trace_dir, module, names, calls):
    path = glob.glob(os.path.join(trace_dir, "**", "*.trace.json.gz"), recursive=True)[0]
    ev = json.load(gzip.open(path))["traceEvents"]
    pname = {e["pid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
    gpu = {p for p, n in pname.items() if "GPU" in n or "/device:" in n and "CPU" not in n}
    ks = [
        e
        for e in ev
        if e.get("ph") == "X"
        and (e.get("args") or {}).get("hlo_module", "").startswith(module)
        and (not gpu or e["pid"] in gpu)
    ]
    t, n, top = collections.Counter(), collections.Counter(), collections.Counter()
    for e in ks:
        ph = classify(names.get(e["args"].get("hlo_op")))
        t[ph] += e.get("dur", 0) / 1e3 / calls
        n[ph] += 1 / calls
        top[e["args"].get("hlo_op")] += e.get("dur", 0) / 1e3 / calls
    span = (max(e["ts"] + e.get("dur", 0) for e in ks) - min(e["ts"] for e in ks)) / 1e3 / calls if ks else 0
    return dict(
        device=bool(gpu),
        kernel_ms=dict(t),
        kernels=dict(n),
        kernels_total=sum(n.values()),
        kernel_ms_total=sum(t.values()),
        span_ms=span,
        top_ops={k: [round(v, 4), classify(names.get(k)), (names.get(k) or "")[-160:]] for k, v in top.most_common(15)},
    )


def run_row(variant, mode, batch, size, nfreq, seed, reps, trace_calls, design, keep="", cache=""):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from difo.utils import sigmoid_bounding

    if cache:  # reference memo + XLA cache: cheaper build; compile_s is then a cache hit only for repeated shapes
        import difo

        difo.enable_startup_caches(cache)
    instrument()
    row = dict(
        variant=variant,
        mode=mode,
        batch=batch,
        size=size,
        nfreq=nfreq,
        seed=seed,
        backend=jax.default_backend(),
        device=str(jax.devices()[0]),
        load=os.getloadavg()[0],
        xla_flags=os.environ.get("XLA_FLAGS", ""),
    )
    t = time.perf_counter()
    prob = build(seed, variant, size, nfreq)
    row["build_s"] = time.perf_counter() - t
    row["core_info"] = {
        k: v
        for k, v in getattr(getattr(prob, "_eval_core", None), "info", {}).items()
        if isinstance(v, (bool, int, str))
    }
    if design is not None:
        x = jnp.asarray(np.tile(np.asarray(design, float), (batch, 1)))
    else:
        z = np.random.default_rng(0).normal(0, 2, (batch, prob.n_params))
        x = jax.vmap(lambda z: sigmoid_bounding(z, jnp.asarray(prob.bounds)))(jnp.asarray(z))
    f = (
        (lambda x: prob.objective_function_aux(x)[0])
        if mode == "value"
        else jax.value_and_grad(lambda x: prob.objective_function_aux(x), has_aux=True)
    )

    def profiled(x):
        return jax.vmap(f)(x)

    jf = jax.jit(profiled)
    t = time.perf_counter()
    lowered = jf.lower(x)
    row["lower_s"] = time.perf_counter() - t
    t = time.perf_counter()
    compiled = lowered.compile()
    row["compile_s"] = time.perf_counter() - t
    mem = compiled.memory_analysis()
    for k in ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes", "generated_code_size_in_bytes"):
        row[k.replace("_size_in", "")] = int(getattr(mem, k, -1)) if mem is not None else -1
    txt = compiled.as_text()
    entry = txt[txt.index("ENTRY") :]
    entry = entry[: entry.index("\n}")]
    kinds = collections.Counter(re.findall(r" = [^ ]+ ([a-z\-]+)\(", entry))
    row["entry_kernels"] = sum(
        v for k, v in kinds.items() if k not in ("parameter", "constant", "get-tuple-element", "tuple", "bitcast")
    )
    row["hlo_lines"] = txt.count("\n")
    out = jax.block_until_ready(compiled(x))
    row["finite"] = bool(all(np.all(np.isfinite(np.asarray(l))) for l in jax.tree_util.tree_leaves(out)))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(compiled(x))
        ts.append(time.perf_counter() - t)
    row.update(
        call_ms_median=1e3 * statistics.median(ts),
        call_ms_min=1e3 * min(ts),
        designs_per_s=batch / statistics.median(ts),
    )
    with tempfile.TemporaryDirectory() as d:
        with jax.profiler.trace(d, create_perfetto_trace=True):
            for _ in range(trace_calls):
                jax.block_until_ready(compiled(x))
        row["trace"] = parse_trace(d, "jit_profiled", op_names(txt), trace_calls)
        if keep:
            import shutil

            os.makedirs(keep, exist_ok=True)
            src = glob.glob(os.path.join(d, "**", "*.trace.json.gz"), recursive=True)[0]
            shutil.copy(src, os.path.join(keep, f"{variant}_{mode}_b{batch}_s{size}_f{nfreq}.trace.json.gz"))
    st = jax.devices()[0].memory_stats() or {}
    row["device_peak_bytes"] = int(st.get("peak_bytes_in_use", -1))
    row["peak_rss_bytes"] = _rss()
    return row


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["v1"], help=f"differometor or {sorted(VARIANTS)}")
    ap.add_argument("--modes", nargs="+", default=["vg", "value"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 8, 16, 32])
    ap.add_argument("--sizes", type=int, nargs="+", default=[3])
    ap.add_argument("--nfreqs", type=int, nargs="+", default=[50])
    ap.add_argument("--seed", type=int, default=1491006541)
    ap.add_argument("--design", default="", help="JSONL with best_bounded; evaluate the first design of --seed")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--trace-calls", type=int, default=3)
    ap.add_argument("--out", default="profile.json")
    ap.add_argument("--keep-traces", default="", help="directory to keep each row's perfetto trace")
    ap.add_argument("--cache-dir", default="", help="enable_startup_caches(dir) in every row")
    ap.add_argument("--single", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.single:
        v, m, b, s, nf = json.loads(a.single)
        design = None
        if a.design:
            ds = [json.loads(l) for l in open(a.design)]
            design = next(d["best_bounded"] for d in ds if d["topology_seed"] == a.seed)
        try:
            row = run_row(v, m, b, s, nf, a.seed, a.reps, a.trace_calls, design, a.keep_traces, a.cache_dir)
        except Exception as exc:  # noqa: BLE001  (OOM etc.)
            row = dict(
                variant=v,
                mode=m,
                batch=b,
                size=s,
                nfreq=nf,
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
                peak_rss_bytes=_rss(),
            )
        print("ROW " + json.dumps(row), flush=True)
        return
    rows = json.load(open(a.out)) if os.path.exists(a.out) else []
    done = {(r["variant"], r["mode"], r["batch"], r["size"], r["nfreq"]) for r in rows}
    for s in a.sizes:
        for nf in a.nfreqs:
            for v in a.variants:
                for m in a.modes:
                    for b in a.batches:
                        if (v, m, b, s, nf) in done:
                            continue
                        cmd = [
                            sys.executable,
                            __file__,
                            "--single",
                            json.dumps([v, m, b, s, nf]),
                            "--seed",
                            str(a.seed),
                            "--reps",
                            str(a.reps),
                            "--trace-calls",
                            str(a.trace_calls),
                            "--design",
                            a.design,
                            "--keep-traces",
                            a.keep_traces,
                            "--cache-dir",
                            a.cache_dir,
                        ]
                        p = subprocess.run(cmd, capture_output=True, text=True)
                        got = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("ROW ")]
                        row = (
                            got[0]
                            if got
                            else dict(
                                variant=v,
                                mode=m,
                                batch=b,
                                size=s,
                                nfreq=nf,
                                error=f"exit {p.returncode}: {p.stderr[-400:]}",
                            )
                        )
                        rows.append(row)
                        tr = row.get("trace", {})
                        print(
                            json.dumps(
                                {
                                    k: row.get(k)
                                    for k in (
                                        "variant",
                                        "mode",
                                        "batch",
                                        "size",
                                        "nfreq",
                                        "call_ms_median",
                                        "temp_bytes",
                                        "error",
                                    )
                                }
                            ),
                            {k: round(v_, 2) for k, v_ in tr.get("kernel_ms", {}).items()},
                            flush=True,
                        )
                        with open(a.out, "w") as fh:
                            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
