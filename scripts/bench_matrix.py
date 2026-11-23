"""Setup x workload matrix: what a user waits for, through the public API only.

Every cell runs in a fresh subprocess, so imports, builds and compiles are all paid.

    python scripts/bench_matrix.py --variants differometor branch --setups voyager aligo \
        --workloads eager jit vmap --out matrix.json
    python scripts/bench_matrix.py --variants branch=/path/to/src main=/other/src ...

variant   ``differometor`` is ``import differometor as df`` (the package must be installed); any other name is
          ``import differometor_fast as df``, optionally ``name[:profile][=src_dir]`` to pick
          a profile (``DIFFEROMETOR_FAST_PROFILE``) and a checkout (prepended to ``PYTHONPATH``).
setup     ``voyager[:mode]``, ``aligo[:mode]`` (the stock setups; mode defaults to
          space_modulation), ``voyager-tuning`` (a carrier sweep), or ``uifo:SIZE:SEED``
          (dfbench's random UIFO topology, built as a Setup; needs dfbench).
          ``@N`` sets the number of frequencies (default 100), e.g. ``aligo@30``.
workload  eager  import, build, then ``df.simulate(**arrays)`` without jit: first call and the
                 median of later calls
          jit    import, build, ``jit(value_and_grad(loss))``: first call, then warm value and
                 warm value_and_grad medians
          vmap   ``jit(vmap(value_and_grad(loss)))`` at ``--batch``: first call, warm median

``loss`` is ``mean(log(noise / |signal at the first detector port|))`` over the sweep. Every
timed call gets its own parameter vector (a 1e-6 relative perturbation), so no call can be
answered from a cache of the previous one. ``first_total_s`` is process start to first result.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time


def _setup(spec, df):
    """(setup, optimization pairs, changing pairs, changing values) for a setup spec."""
    import numpy as np

    name, _, count = spec.partition("@")
    count = int(count or 100)
    kind, _, rest = name.partition(":")
    if kind == "uifo":
        from dfbench.problems.uifo.uifo_problem import UIFOProblem

        size, seed = (int(v) for v in rest.split(":"))
        problem = UIFOProblem(size=size, topology_seed=seed)
        setup, pairs = problem._setup[0], problem.optimization_pairs
        return setup, pairs, [("f", "frequency")], np.logspace(np.log10(20), np.log10(5000), count)[None]
    setups = df.setups

    if kind == "voyager-tuning":
        setup, pairs = setups.voyager("space_modulation")
        return setup, pairs, [("bs", "tuning")], np.linspace(0.0, 1.0, count)[None]
    setup, pairs = getattr(setups, kind)(rest or "space_modulation")
    return setup, pairs, [("f", "frequency")], np.logspace(np.log10(20), np.log10(5000), count)[None]


def single(variant, spec, workload, batch, reps):
    row = dict(variant=variant, setup=spec, workload=workload)
    t0 = time.perf_counter()
    if variant.split(":")[0] == "differometor":
        import differometor as df
        import differometor.setups  # noqa: F401
    else:
        import differometor_fast as df
    row["import_s"] = time.perf_counter() - t0
    t = time.perf_counter()
    setup, pairs, changing, values = _setup(spec, df)
    row["setup_s"] = time.perf_counter() - t
    row["jax_before_build"] = "jax" in sys.modules
    if "jax" in sys.modules:  # differometor's own builder expects a JAX array
        values = sys.modules["jax"].numpy.asarray(values)
    t = time.perf_counter()
    arrays, ports, *_ = df.run_build_step(setup, changing, values, pairs)
    row["build_s"] = time.perf_counter() - t
    import numpy as np

    port = int(np.asarray(ports).ravel()[0])
    arrays.pop("optimized_parameters", None)
    values = np.asarray(arrays["optimized_value_indices"])
    x = np.zeros(int(values.max()) + 1)
    x[values] = np.asarray(arrays["parameters"])[0, np.asarray(arrays["optimized_parameter_indices"])].real
    rng = np.random.default_rng(0)

    def point(shape=()):
        return x * (1 + 1e-6 * rng.normal(size=(*shape, x.size)))

    if workload == "eager":
        as_input = (lambda v: v) if "jax" not in sys.modules else sys.modules["jax"].numpy.asarray
        t = time.perf_counter()
        out = df.simulate(as_input(point()), **arrays)
        np.asarray(out[2])
        row["first_s"] = time.perf_counter() - t
        row["jax_after_first"] = "jax" in sys.modules
        row["first_total_s"] = row["import_s"] + row["setup_s"] + row["build_s"] + row["first_s"]
        ts = []
        for _ in range(reps):
            p = as_input(point())
            t = time.perf_counter()
            out = df.simulate(p, **arrays)
            np.asarray(out[2])
            ts.append(time.perf_counter() - t)
        row["warm_ms"] = statistics.median(ts) * 1e3
        row["noise_sum"] = float(np.sum(np.asarray(out[2])))
        return row

    import jax
    import jax.numpy as jnp

    def loss(p):
        carrier, signal, noise = df.simulate(p, **arrays)
        detected = df.signal_detector(carrier, signal)[port]
        return jnp.mean(jnp.log(noise.reshape(-1, detected.shape[-1])[0] / jnp.abs(detected)))

    def clock(fn, shape=()):
        ts = []
        for _ in range(reps):
            arg = jnp.asarray(point(shape))
            t = time.perf_counter()
            jax.block_until_ready(fn(arg))
            ts.append(time.perf_counter() - t)
        return statistics.median(ts) * 1e3

    if workload == "jit":
        vg, value = jax.jit(jax.value_and_grad(loss)), jax.jit(loss)
        t = time.perf_counter()
        v, g = jax.block_until_ready(vg(jnp.asarray(x)))
        row["first_s"] = time.perf_counter() - t
        row["first_total_s"] = row["import_s"] + row["setup_s"] + row["build_s"] + row["first_s"]
        row["warm_vg_ms"] = clock(vg)
        jax.block_until_ready(value(jnp.asarray(x)))
        row["warm_value_ms"] = clock(value)
        row["loss"], row["grad_norm"] = float(v), float(jnp.linalg.norm(g))
    else:
        vg = jax.jit(jax.vmap(jax.value_and_grad(loss)))
        t = time.perf_counter()
        v, g = jax.block_until_ready(vg(jnp.asarray(point((batch,)))))
        row["first_s"] = time.perf_counter() - t
        row["first_total_s"] = row["import_s"] + row["setup_s"] + row["build_s"] + row["first_s"]
        row["warm_vg_ms"] = clock(vg, (batch,))
        row["designs_per_s"] = batch / (row["warm_vg_ms"] / 1e3)
        row["loss"], row["grad_norm"] = float(v[0]), float(jnp.linalg.norm(g[0]))
    row["device"] = str(jax.devices()[0])
    return row


def _cell(row, workload):
    if not row or "error" in row:
        return "failed" if row else "–"
    start = row["import_s"] + row["build_s"] + row["first_s"]
    if workload == "eager":
        return f"{start:.2f} s / {row['warm_ms']:.3g} ms"
    if workload == "jit":
        return f"{start:.2f} s / {row['warm_vg_ms']:.3g} ms"
    return f"{start:.2f} s / {row['designs_per_s']:.3g}/s"


def table(rows):
    """Markdown: one line per (setup, workload), one column per variant. Each cell is
    import + build + first call, then the warm median (eager call, value_and_grad) or the
    batched throughput in designs per second."""
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    cells = {(r["setup"], r["workload"], r["variant"]): r for r in rows}
    lines = ["| setup | workload | " + " | ".join(variants) + " |", "|---|---|" + "---:|" * len(variants)]
    for setup, workload in dict.fromkeys((r["setup"], r["workload"]) for r in rows):
        found = [_cell(cells.get((setup, workload, v)), workload) for v in variants]
        lines.append(f"| {setup} | {workload} | " + " | ".join(found) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", metavar="JSON", help="print the Markdown table of a finished run and exit")
    ap.add_argument("--variants", nargs="+", default=["differometor", "branch"])
    ap.add_argument("--setups", nargs="+", default=["voyager", "aligo"])
    ap.add_argument("--workloads", nargs="+", default=["eager", "jit", "vmap"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", default="matrix.json")
    ap.add_argument("--single", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.table:
        with open(a.table) as fh:
            print(table(json.load(fh)))
        return
    if a.single:
        print("ROW " + json.dumps(single(*a.single, a.batch, a.reps)), flush=True)
        return
    rows = []
    for spec in a.setups:
        for workload in a.workloads:
            for variant in a.variants:
                label, _, src = variant.partition("=")
                name, _, profile = label.partition(":")
                env = dict(os.environ)
                env.setdefault("JAX_PLATFORMS", "cpu")
                if src:
                    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
                if profile:
                    env["DIFFEROMETOR_FAST_PROFILE"] = profile
                else:
                    env.pop("DIFFEROMETOR_FAST_PROFILE", None)
                cmd = [sys.executable, os.path.abspath(__file__), "--batch", str(a.batch), "--reps", str(a.reps)]
                try:
                    p = subprocess.run(
                        [*cmd, "--single", label, spec, workload],
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=a.timeout,
                    )
                    lines = [x for x in p.stdout.splitlines() if x.startswith("ROW ")]
                    row = json.loads(lines[-1][4:]) if lines else dict(error=(p.stderr or p.stdout)[-600:])
                except subprocess.TimeoutExpired:
                    row = dict(error=f"timeout after {a.timeout:.0f} s")
                row.update(variant=label, setup=spec, workload=workload)
                rows.append(row)
                print(json.dumps(row), flush=True)
                with open(a.out, "w") as fh:
                    json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
