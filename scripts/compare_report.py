"""Tables of ``scripts/compare.py``: raw rows -> ``compare.json``, ``headline.json``, ``REPORT.md``
and the documentation page.  Standard library only."""

from __future__ import annotations

import datetime
import json
import os

import compare_cases as C
from compare_metrics import (
    NAMES,
    TOOLS,
    Report,
    collect,
    error,
    med,
    memory,
    millis,
    rate,
    ratio_summary,
    seconds,
    table,
)

FEATURES = [
    ("Carrier, signal sidebands, optomechanics, quantum noise", "yes", "yes", "yes"),
    ("Reverse-mode gradients", "yes (native adjoint with output cotangents, or JAX)",
     "yes (JAX)", "finite differences, N + 1 runs"),
    ("`jit` / `vmap` batching of designs", "yes", "yes", "no: loop, `Series` of actions, or processes"),
    ("GPU", "through JAX (`configure(device=\"gpu\")`); not run here", "through JAX; not run here", "no"),
    ("Native compiled kernel", "{native}", "no (XLA-compiled JAX programs)", "yes (Cython, KLU)"),
    ("Runs without importing JAX", "{nojax}", "no", "yes (does not use JAX)"),
    ("Finesse physics conventions", "{physics}", "four deviations (docs/accuracy.md)", "the reference"),
    ("Balanced-homodyne quantum noise", "yes (`qhd`)", "yes (`qhd`)", "no detector in 3.0.2 (`qnoised` per port)"),
    ("Change any parameter between evaluations", "yes (parameter vector)", "yes (parameter vector)",
     "by assignment; inside one run not R/T/L together, not `alpha`"),
    ("Higher-order spatial modes, RF modulation, locks, control loops", "no (plane waves, audio sidebands)",
     "no (plane waves, audio sidebands)", "yes"),
    ("Input", "Python `Setup` (differometor's API)", "Python `Setup`", "KatScript or Python API"),
]  # fmt: skip


def times(value):
    return f"{value:.2f}×" if value < 10 else f"{value:,.0f}×"


def headline(report, case="aligo", points=100, threads="all"):
    """The numbers of one case in the form a README table or a chart script reads."""
    data = report.data
    cells = {tool: report.get(tool, case, points, threads) for tool in TOOLS}
    accuracy = data.get("accuracy", {}).get(case, {})
    sensitivity_error = {tool: accuracy.get(tool, {}).get("sensitivity") for tool in TOOLS}
    install = data.get("install", {})

    def row(key, label, unit, better, field, scale=1.0, note=""):
        values = {tool: (cells[tool][field] * scale if field in cells[tool] else None) for tool in TOOLS}
        return dict(id=key, label=label, unit=unit, better=better, note=note, **values)

    rows = [
        row("import", "Import", "s", "lower", "import_s"),
        row("build", "Model build", "s", "lower", "build_s"),
        row("first_result", "Time to first result", "s", "lower", "first_s", note="worker start to first output"),
        row("warm_eval", "Warm evaluation", "ms", "lower", "eval_ms"),
        row("gradient", "Value and gradient", "ms", "lower", "grad_ms",
            note="Finesse: forward differences, N + 1 runs"),
        row("batch", "Batched evaluations", "designs/s", "higher", "batch_per_s"),
        row("batch_gradient", "Batched gradients", "designs/s", "higher", "batch_grad_per_s",
            note="Finesse: no automatic differentiation"),
        row("memory_eval", "Peak memory, warm evaluation session", "MiB", "lower", "eval_rss_mb"),
        row("memory_gradient", "Peak memory, gradient", "MiB", "lower", "grad_rss_mb"),
        row("cpu_first", "CPU seconds to first result", "s", "lower", "first_cpu_s"),
    ]  # fmt: skip
    rows.append(
        dict(id="install_size", label="Install size", unit="MiB", better="lower", note="site-packages of a fresh venv",
             **{tool: install.get(tool, {}).get("site_packages_mb") for tool in TOOLS})
    )  # fmt: skip
    rows.append(
        dict(id="install_distributions", label="Installed distributions", unit="", better="lower", note="",
             **{tool: install.get(tool, {}).get("distributions") for tool in TOOLS})
    )  # fmt: skip
    rows.append(
        dict(id="accuracy", label="Largest sensitivity error vs. extended-precision truth", unit="relative",
             better="lower", note="maximum over the accuracy frequency grid", **sensitivity_error)
    )  # fmt: skip
    parameters = cells["difo"].get("parameters") or cells["finesse"].get("parameters")
    return dict(
        case=case,
        label=C.LABELS[case],
        points=points,
        threads=threads,
        parameters=parameters,
        machine=data["machine"].get("cpu"),
        difo_commit=data["labels"]["difo"],
        rows=rows,
    )


# --------------------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------------------
def features(data):
    cells = [v for v in data["cells"].values() if v["tool"] == "difo"]
    eager = [c.get("native_eager") for c in cells if "native_eager" in c]
    jitted = [c.get("native_jit") for c in cells if c.get("native_jit") is not None]
    if eager and all(eager):
        native = "yes (C++): concrete calls" + (
            " and under `jit`/`vmap`/`grad`" if jitted and all(jitted) else "; JAX engine under `jit` at this commit"
        )
    else:
        native = "optional C++ kernel (not loaded in this run)"
    free = [c.get("jax_free_eager") for c in cells if "jax_free_eager" in c]
    nojax = "yes: simulation, batches and adjoint" if free and all(free) else "no"
    errors = [row.get("difo", {}).get("sensitivity") for row in data.get("accuracy", {}).values()]
    errors = [e for e in errors if e is not None]
    physics = "default model"
    if errors:
        physics += f" (largest sensitivity error here {error(max(errors))})"
    fill = dict(native=native, nojax=nojax, physics=physics)
    return [[name, *(text.format(**fill) for text in columns)] for name, *columns in FEATURES]


def page(data, title, intro):
    report = Report(data)
    m, method, labels = data["machine"], data["method"], data["labels"]
    versions = data["versions"]
    out = [f"# {title}", "", intro, ""]
    load = data.get("load1", {})
    load_note = (
        f"One-minute system load at session start ranged from {load['min']:.1f} to {load['max']:.1f} "
        f"(median {load['median']:.1f})."
        if load
        else ""
    )
    difo_version = versions.get("difo", {})
    jax = difo_version.get("jax_extra", difo_version).get("jax")
    out += [
        f"Machine: {m.get('cpu')} ({m.get('performance_cores')} performance + {m.get('efficiency_cores')} efficiency cores, "
        f"{m.get('memory_gb')} GB), {m.get('os')}, Python {versions.get('difo', {}).get('python')}. "
        f"difo wheel at `{labels['difo']}`. The difo JAX path and differometor 0.0.5 used JAX {jax} and "
        f"{versions.get('differometor', {}).get('jax')}, respectively. "
        f"Measured {data['measured_on']}. {load_note}",
        "",
    ]
    for case in ("aligo", "voyager", "uifo3"):
        if not report.get("difo", case, 100, "all"):
            continue
        h = headline(report, case)
        out += [f"## {h['label']}: all metrics", ""]
        rows = []
        for r in h["rows"]:

            def show(v, r=r):
                if v is None:
                    return "n/a"
                if r["unit"] == "s":
                    return seconds(v)
                if r["unit"] == "ms":
                    return millis(v)
                if r["unit"] == "MiB":
                    return memory(v)
                if r["unit"] == "relative":
                    return error(v)
                if r["unit"] == "":
                    return f"{v:.0f}"
                return rate(v)

            label = r["label"] + (f" ({r['unit']})" if r["unit"] == "designs/s" else "")
            rows.append([label, *(show(r[tool]) for tool in TOOLS)])
        out += [table(["", *(NAMES[t] for t in TOOLS)], rows), ""]
        out += [
            f"{h['label']}, {h['points']} frequencies, {h['parameters'] or 0:.0f} optimized parameters, all threads. "
            "The first-result table identifies the fastest path for each tool.",
            "",
        ]
    out += ["## How much faster", ""]
    rows = []
    for label, metric, higher in (
        ("Time to first result", "first_s", False),
        ("Warm evaluation", "eval_ms", False),
        ("Gradient", "grad_ms", False),
        ("Batched evaluations (128)", "batch_per_s", True),
        ("Batched gradients (128)", "batch_grad_per_s", True),
        ("Peak memory, warm evaluation session", "eval_rss_mb", False),
    ):
        summary = ratio_summary(report, metric, higher)
        cells = []
        for other in ("differometor", "finesse"):
            s = summary.get(other)
            cells.append(
                f"{times(s['geomean'])} ({times(s['low'])} – {times(s['high'])}, {s['cases']} cases)" if s else "n/a"
            )
        rows.append([label, *cells])
    out += [
        table(["difo against", "differometor 0.0.5", "Finesse 3.0.2"], rows),
        "",
        "Geometric mean and range across cases with 100 points and all threads. Above 1× favors difo. "
        "Only cases both tools completed count.",
        "",
    ]
    out += [
        "## Start-up",
        "",
        "### Import",
        "",
        report.grid(lambda c: seconds(c.get("import_s")), threads=("all",), points=[100], cases=["aligo"]),
        "",
        "The import a first evaluation needs (difo: no JAX). With JAX, as a jitted or differentiated call needs: difo "
        + seconds(report.get("difo", "aligo", 100, "all").get("import_with_jax_s"))
        + ".",
        "",
        "### Model build",
        "",
        "From the description of the interferometer to something that can be evaluated: `Setup` and `run_build_step` "
        "for difo and differometor, the Python API (`Model`, `connect`, detectors) for Finesse.",
        "",
        report.grid(lambda c: seconds(c.get("build_s")), threads=("all",)),
        "",
        "### First result",
        "",
        "From the start of a fresh worker to its first output. This includes import, build, first evaluation (for differometor the "
        "faster of its eager call and its jitted call, named in the cell).",
        "",
        report.grid(report.first),
        "",
        "## Warm evaluation",
        "",
        "One new design, all outputs (photodiode power, demodulated signal, quantum noise). difo and differometor: the "
        "faster of the plain call and the jitted call.",
        "",
        report.grid(report.evaluation),
        "",
        "## Gradient",
        "",
        "Value and gradient of the mean log sensitivity with respect to every optimized parameter. difo uses the "
        "faster of its native adjoint and `jit(value_and_grad)`. The native path evaluates the same objective "
        "with NumPy and supplies its analytical cotangents. differometor uses `jit(value_and_grad)`. Finesse uses a "
        "forward-difference gradient, N + 1 runs with one parameter changed in each, measured in full.",
        "",
        report.grid(report.gradient),
        "",
        "The first jitted gradient call includes tracing, compilation and execution.",
        "",
        report.grid(lambda c: seconds(c.get("grad_compile_s")), threads=("all",), points=[100]),
        "",
        "## Batched throughput",
        "",
        f"Designs per second for a batch of {method['batch']} designs, 100 points. difo uses the faster of "
        "native batching and `jit(vmap(...))`. Native batching groups designs to bound live optical outputs. "
        "differometor uses `jit(vmap(...))`. Finesse uses the fastest of a loop over the designs, one `Series` of `Change` + `Xaxis` actions "
        "(where Finesse can change the parameters inside one run), and, with all threads, a pool of "
        f"{m.get('cpus')} processes with one model each.",
        "",
        "### Evaluations",
        "",
        report.grid(report.batch, points=[100]),
        "",
        "### Gradients",
        "",
        report.grid(report.batch_grad, points=[100]),
        "",
        "## Memory",
        "",
        "Peak resident set size since process start (`ru_maxrss`). Each memory cell uses the lowest peak "
        "of the completed paths for that workload. A timing cell can use a different path. Raw cells record both paths.",
        "",
        "### After warm evaluations",
        "",
        report.grid(lambda c: memory(c.get("eval_rss_mb")), threads=("all",)),
        "",
        "### After gradients",
        "",
        report.grid(lambda c: memory(c.get("grad_rss_mb")), threads=("all",)),
        "",
        f"### After a batch of {method['batch']} evaluations",
        "",
        report.grid(
            lambda c: memory(c.get("batch_rss_mb")) if c.get("batch_rss_mb") else report.missing(c, "batch"),
            threads=("all",),
            points=[100],
        ),
        "",
        "Finesse reports the parent process peak. Pool workers also use memory "
        "when the table selects the process pool.",
        "",
        f"### After a batch of {method['batch']} gradients",
        "",
        report.grid(lambda c: memory(c.get("batch_grad_rss_mb")), threads=("all",), points=[100]),
        "",
        "## CPU seconds",
        "",
        "CPU time of the process, all threads. To the first result:",
        "",
        report.grid(lambda c: seconds(c.get("first_cpu_s"))),
        "",
        "Per warm evaluation:",
        "",
        report.grid(lambda c: millis(c.get("eval_cpu_ms"))),
        "",
        "Per gradient:",
        "",
        report.grid(lambda c: millis(c.get("grad_cpu_ms"))),
        "",
    ]
    install = data.get("install", {})
    if install:
        rows = []
        environments = (*TOOLS, "difo-jax") if "difo-jax" in install else TOOLS
        for tool in environments:
            i = install.get(tool, {})
            big = ", ".join(f"{k} {v:.0f}" for k, v in list(i.get("largest_mb", {}).items())[:4])
            rows.append(
                [
                    NAMES.get(tool, "difo with JAX"),
                    f"`pip install {i.get('install')}`",
                    f"{i['site_packages_mb']:.0f} MiB" if i else "n/a",
                    str(i.get("distributions")),
                    big,
                ]
            )
        out += [
            "## Install footprint",
            "",
            f"A fresh Python {method['python']} virtual environment per tool: size of `site-packages` (file sizes, bytecode "
            "caches excluded) and the number of installed distributions.",
            "",
            table(["tool", "installed with", "site-packages", "distributions", "largest (MiB)"], rows),
            "",
        ]
        declared = install.get("finesse", {}).get("declared")
        if declared:
            out += [
                f"`pip install finesse==3.0.2` alone ({declared['site_packages_mb']:.0f} MiB, {declared['distributions']} "
                f"distributions) does not import: `{declared['import_error']}`. The row above includes IPython.",
                "",
            ]
    accuracy = data.get("accuracy", {})
    if accuracy:
        rows = []
        for case in report.cases:
            entry = accuracy.get(case)
            if not entry:
                continue
            for quantity, name in (
                ("power", "carrier power"),
                ("signal", "signal transfer"),
                ("noise", "quantum noise"),
                ("sensitivity", "sensitivity"),
            ):
                rows.append([f"{C.LABELS[case]}", name, *(error(entry.get(tool, {}).get(quantity)) for tool in TOOLS)])
        out += [
            "## Accuracy",
            "",
            f"Largest relative deviation over {method['accuracy_points']} frequencies from the truth: Finesse's own carrier, "
            "signal and quantum-noise matrices solved in extended precision (double-double residual refinement, "
            "`finesse_reference`). The Finesse column is what Finesse itself prints (its KLU solve). Each tool's outputs "
            "come from its own environment through its default path. The reference covers the nine frequency sweeps. "
            "The carrier-tuning sweep contributes timing and memory data. Finesse 3.0.2 does not print "
            "balanced-homodyne noise or sensitivity.",
            "",
            table(["case", "quantity", *(NAMES[t] for t in TOOLS)], rows),
            "",
        ]
    out += ["## Features", "", table(["", *(NAMES[t] for t in TOOLS)], features(data)), ""]
    checks = data.get("checks", {})
    out += [
        "## Method",
        "",
        "- **Same model.** Every case is one differometor-style `Setup`. difo and differometor build it with their own "
        "`run_build_step`; Finesse gets the model of `finesse_reference.to_finesse` (ports, R/T/L, tunings, suspensions, "
        "signals and detectors mapped one to one), written out once as plain data and rebuilt in the Finesse "
        "environment through Finesse's Python API. The rebuilt model prints the same KatScript as the translator's.",
        "- **Workload.** Each tool takes the same sweep and seeded parameter perturbations. Single evaluations return "
        "photodiode power, demodulated signal and quantum noise. Batched evaluations return mean log sensitivity.",
        *[
            f"  The largest absolute difference in mean log sensitivity against {NAMES[tool]} was "
            f"{error(row['gap'])} ({C.LABELS[row['case']]}, {row['points']} points)."
            for tool, row in checks.get("loss_agreement", {}).items()
        ],
        f"- **Fresh processes.** Each session starts a new process in the tool's virtual environment. "
        f"Cold and warm results use medians across at least {method['reps']} fresh processes "
        f"({method['batch_reps']} for batches). Warm results take the median of at least "
        f"{method['warm_reps']} calls within each process. The raw data records sample counts. "
        "Finesse runs one full numerical gradient per process. An import probe runs first to populate bytecode caches.",
        '- **Threads.** "1 thread" sets `DIFO_NATIVE_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, '
        '`VECLIB_MAXIMUM_THREADS` to 1 and `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`; "all threads" sets nothing. '
        "The CPU-seconds tables show process CPU use. The single-thread settings limit numerical runtimes without pinning a core.",
        f"- **Limits.** A session that exceeds {method['rss_cap_gb']:g} GiB of resident memory or {method['timeout_s'] / 60:.0f} "
        "minutes is stopped and reported as such. A worker killed by the operating system is marked SIGKILL.",
        "- **Coverage.** Both grids have eager and jitted measurements where the tool supports them. "
        "The 128-design batches use 100 points. The long-grid differometor measurements use its jitted path.",
        "- **Installation.** Both difo environments use the same wheel. The core environment serves eager and native batch "
        "sessions. The `jax` extra serves JIT sessions. The install table measures the core environment.",
        "",
        "## Caveats",
        "",
        "- One machine (Apple silicon, macOS). Other agents' jobs ran on it during the measurement; the timed sessions "
        "were serialized using `/tmp/feyer-bench.lock`. Peak system loads may include other jobs. Raw "
        "per-process rows are in `compare.json`.",
        "- Finesse is a much broader tool (higher-order modes, RF modulation, control loops, a large component "
        "library). The comparison covers the plane-wave, audio-sideband physics the three tools share.",
        '- Finesse\'s "first result" builds the model through its Python API; parsing KatScript instead is the same model.',
        "- A balanced-homodyne readout (Voyager) has no quantum-noise detector in Finesse 3.0.2. Finesse is timed with "
        "one `qnoised` per homodyne photodiode. Its timing objective uses the first noise channel and the differential "
        "signal. Finesse holds the homodyne phase fixed.",
        "- Finesse uses finite differences for gradient timing. With a relative "
        "step of 1e-6, its gradients have truncation and rounding error.",
        "- differometor's batch sessions build one dense system per design and frequency; where that exceeds the memory "
        "cap the cell says so, and the gradients table gives its sequential rate (1 / warm gradient time).",
        "- GPU paths exist in difo and differometor through JAX and were not measured (no supported GPU here).",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python scripts/compare.py envs     --root .compare     # venvs: this checkout, differometor==0.0.5, finesse==3.0.2",
        "python scripts/compare.py prepare  --root .compare     # Finesse models of the cases, checked against the translator",
        "python scripts/compare.py run      --root .compare --budget 0",
        "python scripts/compare.py accuracy --root .compare",
        "python scripts/compare.py report   --root .compare --out results --docs docs/benchmarks.md",
        "```",
        "",
        "`uv` creates the environments. `run --tools difo` measures this package again and keeps the other columns.",
        "",
    ]
    return "\n".join(out)


def loss_agreement(cells, raw):
    """Maximum absolute difference of the mean log sensitivity against each tool."""
    no_finesse_readout = {r["case"] for r in raw.get("finesse", []) if r.get("sensitivity_printable") is False}
    worst = {}
    for case in C.CASES:
        for points in (100, 1000):
            reference = cells.get(f"difo|{case}|{points}|all", {}).get("loss")
            if reference is None:
                continue
            for tool in ("differometor", "finesse"):
                value = cells.get(f"{tool}|{case}|{points}|all", {}).get("loss")
                if value is None or (tool == "finesse" and case in no_finesse_readout):
                    continue
                gap = abs(reference - value)
                if tool not in worst or gap > worst[tool]["gap"]:
                    worst[tool] = dict(gap=gap, case=case, points=points)
    return worst


def write(args):
    root = os.path.abspath(args.root)
    cells, labels = collect(root, args.label or None, args.batch, args.reps, args.batch_reps)

    def load(name, default=None):
        path = os.path.join(root, name)
        return json.load(open(path)) if os.path.exists(path) else (default if default is not None else {})

    probes = {tool: load(f"probe-{tool}.json") for tool in TOOLS}
    accuracy = {case: {tool: row[tool] for tool in TOOLS if tool in row} for case, row in load("accuracy.json").items()}
    raw = {}
    for tool in TOOLS:
        path = os.path.join(root, "raw", f"{tool}.jsonl")
        if os.path.exists(path):
            with open(path) as handle:
                raw[tool] = [row for row in map(json.loads, handle) if row["label"] == labels[tool]]
    machine = next((p["machine"] for p in probes.values() if "machine" in p), {})
    loads = [row["load1"] for rows in raw.values() for row in rows]
    measured_dates = sorted(
        {row["started_at"][:10] for rows in raw.values() for row in rows if "started_at" in row}
        or {p["date"][:10] for p in probes.values() if "date" in p}
    )
    data = dict(
        measured_on=" to ".join(dict.fromkeys(measured_dates[:1] + measured_dates[-1:])) or "unknown",
        load1=dict(min=min(loads), median=med(loads), max=max(loads)) if loads else {},
        date=datetime.datetime.now().isoformat(timespec="seconds"),
        machine=machine,
        labels=labels,
        versions={
            tool: {k: v for k, v in p.items() if k not in ("machine", "executable", "module_file")}
            for tool, p in probes.items()
        },
        method=dict(
            python="3.12",
            reps=args.reps,
            batch_reps=args.batch_reps,
            warm_reps=args.warm_reps,
            points=args.points,
            batch_points=args.batch_points,
            skip=args.skip,
            locked=not args.no_lock,
            batch=args.batch,
            rss_cap_gb=args.rss_cap,
            timeout_s=args.timeout,
            accuracy_points=args.accuracy_points,
            threads={
                "1": "DIFO_NATIVE_THREADS and numerical runtime thread limits set to 1",
                "all": "defaults",
            },
        ),
        cases={case: dict(label=C.LABELS[case], sweep=list(C.CASES[case][3])) for case in C.CASES},
        install=load("envs.json"),
        accuracy=accuracy,
        cells=cells,
    )
    data["checks"] = dict(loss_agreement=loss_agreement(cells, raw))
    report = Report(data)
    data["headline"] = {
        case: headline(report, case) for case in ("aligo", "voyager", "uifo3") if report.get("difo", case, 100, "all")
    }
    data["features"] = [
        dict(feature=row[0], difo=row[1], differometor=row[2], finesse=row[3]) for row in features(data)
    ]
    data["ratios"] = {
        metric: ratio_summary(report, metric, higher)
        for metric, higher in (
            ("first_s", False),
            ("eval_ms", False),
            ("grad_ms", False),
            ("batch_per_s", True),
            ("batch_grad_per_s", True),
        )
    }
    out = os.path.abspath(args.out or root)
    os.makedirs(out, exist_ok=True)
    intro = (
        "difo against [differometor](https://github.com/artificial-scientist-lab/Differometor) 0.0.5 and "
        "[Finesse](https://finesse.ifosim.org) 3.0.2 on the same machine: the same interferometers, the same "
        "frequencies, a fresh process and a fresh virtual environment per tool. Generated by `scripts/compare.py`; "
        "nothing on this page is typed by hand."
    )
    text = page(data, "Benchmarks", intro)
    with open(os.path.join(out, "REPORT.md"), "w") as handle:
        handle.write(text)
    with open(os.path.join(out, "headline.json"), "w") as handle:
        json.dump(
            dict(data["headline"], ratios=data["ratios"], machine=machine, labels=labels, date=data["date"]),
            handle,
            indent=1,
        )
    with open(os.path.join(out, "compare.json"), "w") as handle:
        json.dump(dict(data, raw=raw), handle, indent=1)
    if args.docs:
        with open(args.docs, "w") as handle:
            handle.write(text + "\n[Earlier benchmark matrices and charts](benchmarks-history.md)\n")
    print(f"wrote {out}/compare.json, headline.json, REPORT.md" + (f" and {args.docs}" if args.docs else ""))
