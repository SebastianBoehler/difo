"""Tables of ``scripts/compare.py``: raw rows -> ``compare.json``, ``headline.json``, ``REPORT.md``
and the documentation page.  Standard library only."""

from __future__ import annotations

import datetime
import json
import math
import os
import statistics

import compare_cases as C

TOOLS = ("difo", "differometor", "finesse")
NAMES = {"difo": "difo", "differometor": "differometor 0.0.5", "finesse": "Finesse 3.0.2"}
THREADS = ("1", "all")
# statistic of a session -> the phase that carries it when the session failed later
RESULT_PHASE = {
    "warm": "warm",
    "grad": "grad",
    "batch": "batch",
    "batch_grad": "batch_grad",
    "batch_loop": "batch_loop",
}

FEATURES = [
    ("Carrier, signal sidebands, optomechanics, quantum noise", "yes", "yes", "yes"),
    ("Reverse-mode automatic differentiation", "yes (JAX)", "yes (JAX)", "no: finite differences, N + 1 runs"),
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


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def stat(row, name):
    """A warm statistic of a session row, also when the session failed in a later phase."""
    if name in row:
        return row[name]
    return row.get("phases", {}).get(RESULT_PHASE.get(name, name), {}).get("result")


def read_rows(root, tool, label=None):
    path = os.path.join(root, "raw", f"{tool}.jsonl")
    if not os.path.exists(path):
        return [], None
    with open(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    label = label or (rows[-1]["label"] if rows else None)
    return [r for r in rows if r["label"] == label], label


def cell(rows, tool, batch):
    """Every reported number of one (tool, case, points, threads)."""
    kinds = {kind: [r for r in rows if r["kind"] == kind] for kind in ("eager", "jit", "batch")}
    good = {kind: [r for r in found if "error" not in r] for kind, found in kinds.items()}

    def phase(found, name, field):
        return med([r["phases"][name][field] for r in found if name in r.get("phases", {})])

    def warm(found, name, field="ms"):
        return med([stat(r, name)[field] for r in found if stat(r, name)])

    out = dict(
        processes={kind: len(found) for kind, found in good.items() if kinds[kind]},
        errors={kind: found[0]["error"] for kind in kinds if (found := [r for r in kinds[kind] if "error" in r])},
        parameters=med([r.get("parameters") for r in rows]),
        load1=med([r.get("load1") for r in rows]),
        loss=med([r.get("loss") for r in good["eager"]]),
    )
    eager, jit, batched = good["eager"], good["jit"], kinds["batch"]
    out.update(
        import_s=phase(eager or jit, "import", "wall_s"),
        import_with_jax_s=phase(jit, "import", "wall_s"),
        build_s=phase(eager or jit, "build", "wall_s"),
    )
    # first result and warm evaluation: the faster of the tool's two paths
    paths = {"eager": eager, "jit": jit}
    firsts = {k: phase(v, "first", "since_start_s") for k, v in paths.items()}
    evals = {k: warm(v, "warm") for k, v in paths.items()}
    for key, values, source in (("first", firsts, "first"), ("eval", evals, "warm")):
        known = {k: v for k, v in values.items() if v is not None}
        if not known:
            continue
        path = min(known, key=known.get)
        unit = "s" if key == "first" else "ms"
        out[f"{key}_{unit}"] = known[path]
        out[f"{key}_path"] = path
        out[f"{key}_by_path"] = known
        out[f"{key}_rss_mb"] = phase(paths[path], source, "peak_rss_mb")
        if key == "first":
            out["first_cpu_s"] = phase(paths[path], "first", "cpu_since_start_s")
            out["first_samples_s"] = sorted(
                r["phases"]["first"]["since_start_s"] for r in paths[path] if "first" in r["phases"]
            )
        else:
            out["eval_cpu_ms"] = warm(paths[path], "warm", "cpu_ms")
            out["eval_samples_ms"] = sorted(stat(r, "warm")["ms"] for r in paths[path] if stat(r, "warm"))
    if tool == "finesse":
        runs = [r["fd_grad"] for r in eager if "fd_grad" in r]
        if runs:
            out.update(
                grad_ms=med([g["s"] for g in runs]) * 1e3,
                grad_cpu_ms=med([g["cpu_s"] for g in runs]) * 1e3,
                grad_runs=runs[0]["runs"],
                grad_method="forward differences",
                grad_rss_mb=phase(eager, "fd_grad", "peak_rss_mb"),
                grad_samples_ms=sorted(g["s"] * 1e3 for g in runs),
            )
        rates = {}
        for name, label in (("batch_loop", "loop"), ("batch_series", "series"), ("batch_pool", "pool")):
            value = warm(batched, name)
            if value:
                rates[label] = batch / value * 1e3
        if rates:
            best = max(rates, key=rates.get)
            out.update(batch_per_s=rates[best], batch_path=best, batch_by_path=rates)
            out["batch_rss_mb"] = phase(batched, "batch_series", "peak_rss_mb")
        failed = [r["batch_series_error"] for r in batched if "batch_series_error" in r]
        if failed:
            out["batch_series_error"] = failed[0]
    else:
        if warm(jit, "grad"):
            out.update(
                grad_ms=warm(jit, "grad"),
                grad_cpu_ms=warm(jit, "grad", "cpu_ms"),
                grad_compile_s=phase(jit, "grad_first", "wall_s"),
                grad_method="reverse-mode autodiff",
                grad_rss_mb=phase(jit, "grad", "peak_rss_mb"),
                grad_samples_ms=sorted(stat(r, "grad")["ms"] for r in jit if stat(r, "grad")),
            )
        for name in ("batch", "batch_grad"):
            value = warm(batched, name)
            if value:
                out[f"{name}_per_s"] = batch / value * 1e3
                out[f"{name}_cpu_ms"] = warm(batched, name, "cpu_ms")
                out[f"{name}_rss_mb"] = phase(batched, name, "peak_rss_mb")
        flags = [r.get("native_kernel_loaded") for r in eager]
        if tool == "difo" and flags:
            out["native_eager"] = all(flags)
            out["native_jit"] = all(r.get("native_kernel_loaded") for r in jit) if jit else None
            out["jax_free_eager"] = not any(r.get("jax_imported") for r in eager)
    return {k: v for k, v in out.items() if v is not None}


def collect(root, label=None, batch=128):
    cells, labels = {}, {}
    for tool in TOOLS:
        rows, labels[tool] = read_rows(root, tool, label if tool == "difo" else None)
        keys = sorted({(r["case"], r["points"], r["threads"]) for r in rows})
        for case, points, threads in keys:
            found = [r for r in rows if (r["case"], r["points"], r["threads"]) == (case, points, threads)]
            cells[f"{tool}|{case}|{points}|{threads}"] = dict(
                tool=tool, case=case, points=points, threads=threads, **cell(found, tool, batch)
            )
    return cells, labels


# --------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------
def sig(value, digits=3):
    if value == 0:
        return "0"
    places = max(0, digits - 1 - math.floor(math.log10(abs(value))))
    return f"{value:,.{places}f}"


def seconds(value):
    if value is None:
        return "n/a"
    if value >= 1:
        return f"{sig(value)} s"
    if value >= 1e-3:
        return f"{sig(value * 1e3)} ms"
    return f"{sig(value * 1e6)} µs"


def millis(value):
    return seconds(None if value is None else value / 1e3)


def rate(value):
    return "n/a" if value is None else sig(value)


def memory(value):
    if value is None:
        return "n/a"
    return f"{sig(value / 1024)} GB" if value >= 1024 else f"{value:.0f} MB"


def error(value):
    return "n/a" if value is None else f"{value:.0e}".replace("e-0", "e-").replace("e+00", "")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" + "---:|" * (len(header) - 1)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


class Report:
    def __init__(self, data):
        self.data, self.cells = data, data["cells"]
        self.cases = [c for c in C.CASES if any(k.split("|")[1] == c for k in self.cells)]
        self.points = sorted({v["points"] for v in self.cells.values()})

    def get(self, tool, case, points, threads):
        return self.cells.get(f"{tool}|{case}|{points}|{threads}", {})

    def row_label(self, case, points):
        unit = "tunings" if case.endswith("-tuning") else "frequencies"
        return f"{C.LABELS[case]}, {points} {unit}"

    def grid(self, value, note=None, threads=THREADS, points=None, cases=None):
        """A table with one row per case and grid and one column per tool and thread setting.
        ``value(cell)`` formats a cell; ``note(cell, tool)`` may add what failed."""
        header = ["case"] + [
            f"{NAMES[tool]}{'' if len(threads) == 1 else ', ' + ('1 thread' if t == '1' else 'all threads')}"
            for tool in TOOLS
            for t in threads
        ]
        rows = []
        for p in points or self.points:
            for case in cases or self.cases:
                found = [self.get(tool, case, p, t) for tool in TOOLS for t in threads]
                if not any(found):
                    continue
                rows.append([self.row_label(case, p)] + [value(c) if c else "–" for c in found])
        return table(header, rows)

    # the cell of a metric that could not be measured: say why
    def missing(self, c, kind):
        reason = c.get("errors", {}).get(kind)
        if not reason:
            return "n/a"
        if "memory cap" in reason:
            return f"> {self.data['method']['rss_cap_gb']:g} GB"
        if "timeout" in reason:
            return f"> {self.data['method']['timeout_s'] / 60:.0f} min"
        return "failed"

    def first(self, c):
        if "first_s" not in c:
            return self.missing(c, "eager")
        return seconds(c["first_s"]) + ("" if c["tool"] != "differometor" else f" ({c['first_path']})")

    def evaluation(self, c):
        if "eval_ms" not in c:
            return self.missing(c, "jit")
        return millis(c["eval_ms"]) + ("" if c["tool"] == "finesse" else f" ({c['eval_path']})")

    def gradient(self, c):
        if "grad_ms" not in c:
            return self.missing(c, "jit" if c["tool"] != "finesse" else "eager")
        return millis(c["grad_ms"]) + (f" ({c['grad_runs']} runs)" if c["tool"] == "finesse" else "")

    def batch(self, c):
        if "batch_per_s" not in c:
            return self.missing(c, "batch")
        return rate(c["batch_per_s"]) + (f" ({c['batch_path']})" if c["tool"] == "finesse" else "")

    def batch_grad(self, c):
        if c["tool"] == "finesse":
            return "n/a" if "grad_ms" not in c else f"{rate(1e3 / c['grad_ms'])} (finite differences)"
        if "batch_grad_per_s" in c:
            return rate(c["batch_grad_per_s"])
        sequential = f"; {rate(1e3 / c['grad_ms'])} one by one" if "grad_ms" in c else ""
        return self.missing(c, "batch") + sequential


def ratio_summary(report, metric, higher=False, threads="all", points=100):
    """Geometric mean (and range) over the cases of how much better difo is than each tool."""
    out = {}
    for other in ("differometor", "finesse"):
        ratios = []
        for case in report.cases:
            a, b = report.get("difo", case, points, threads).get(metric), report.get(other, case, points, threads).get(metric)
            if a and b:
                ratios.append(a / b if higher else b / a)
        if ratios:
            out[other] = dict(
                geomean=math.exp(sum(map(math.log, ratios)) / len(ratios)), low=min(ratios), high=max(ratios), cases=len(ratios)
            )
    return out


def times(value):
    return f"{value:.2f}×" if value < 10 else f"{value:,.0f}×"


def headline(report, case="aligo", points=100, threads="all"):
    """The numbers of one case in the form a README table or a chart script reads."""
    data = report.data
    cells = {tool: report.get(tool, case, points, threads) for tool in TOOLS}
    worst = {}
    for tool in TOOLS:
        found = [
            row.get(tool, {}).get("sensitivity")
            for name, row in data.get("accuracy", {}).items()
            if name.split("-")[0] == case.split("-")[0]
        ]
        found = [v for v in found if v is not None]
        worst[tool] = max(found) if found else None
    install = data.get("install", {})

    def row(key, label, unit, better, field, scale=1.0, note=""):
        values = {tool: (cells[tool][field] * scale if field in cells[tool] else None) for tool in TOOLS}
        return dict(id=key, label=label, unit=unit, better=better, note=note, **values)

    rows = [
        row("import", "Import", "s", "lower", "import_s"),
        row("build", "Model build", "s", "lower", "build_s"),
        row("first_result", "Time to first result", "s", "lower", "first_s", note="process start to first output"),
        row("warm_eval", "Warm evaluation", "ms", "lower", "eval_ms"),
        row("gradient", "Value and gradient", "ms", "lower", "grad_ms",
            note="Finesse: forward differences, N + 1 runs"),
        row("batch", "Batched evaluations", "designs/s", "higher", "batch_per_s"),
        row("batch_gradient", "Batched gradients", "designs/s", "higher", "batch_grad_per_s",
            note="Finesse: no automatic differentiation"),
        row("memory_eval", "Peak memory, one evaluation", "MB", "lower", "eval_rss_mb"),
        row("memory_gradient", "Peak memory, gradient", "MB", "lower", "grad_rss_mb"),
        row("cpu_first", "CPU seconds to first result", "s", "lower", "first_cpu_s"),
    ]  # fmt: skip
    rows.append(
        dict(id="install_size", label="Install size", unit="MB", better="lower", note="site-packages of a fresh venv",
             **{tool: install.get(tool, {}).get("site_packages_mb") for tool in TOOLS})
    )  # fmt: skip
    rows.append(
        dict(id="install_distributions", label="Installed distributions", unit="", better="lower", note="",
             **{tool: install.get(tool, {}).get("distributions") for tool in TOOLS})
    )  # fmt: skip
    rows.append(
        dict(id="accuracy", label="Largest sensitivity error vs. extended-precision truth", unit="relative",
             better="lower", note=f"all {case.split('-')[0]} readouts", **worst)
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
        native = "yes (C++): concrete calls" + (" and under `jit`/`vmap`/`grad`" if jitted and all(jitted) else "; JAX engine under `jit` at this commit")
    else:
        native = "optional C++ kernel (not loaded in this run)"
    free = [c.get("jax_free_eager") for c in cells if "jax_free_eager" in c]
    nojax = "yes: concrete `simulate` calls" if free and all(free) else "no"
    errors = [row.get("difo", {}).get("sensitivity") for row in data.get("accuracy", {}).values()]
    errors = [e for e in errors if e is not None]
    if not errors:
        physics = "see docs/accuracy.md"
    elif max(errors) < 1e-5:
        physics = f"yes (largest sensitivity error here {error(max(errors))})"
    else:
        physics = f"opt-in `physics=\"finesse\"` at this commit (default: differometor's model, error up to {error(max(errors))})"
    fill = dict(native=native, nojax=nojax, physics=physics)
    return [[name, *(text.format(**fill) for text in columns)] for name, *columns in FEATURES]


def page(data, title, intro):
    report = Report(data)
    m, method, labels = data["machine"], data["method"], data["labels"]
    versions = data["versions"]
    out = [f"# {title}", "", intro, ""]
    jax = versions.get("difo", {}).get("jax")
    out += [
        f"Machine: {m.get('cpu')} ({m.get('performance_cores')} performance + {m.get('efficiency_cores')} efficiency cores, "
        f"{m.get('memory_gb')} GB), {m.get('os')}, Python {versions.get('difo', {}).get('python')}. "
        f"difo at `{labels['difo']}` with JAX {jax}; differometor 0.0.5 with JAX {versions.get('differometor', {}).get('jax')}; "
        f"Finesse {versions.get('finesse', {}).get('finesse')}. Measured {data['date'][:10]}. "
        f"Median machine load during the sessions: {sig(med([c.get('load1') for c in report.cells.values()]) or 0, 2)} "
        "(other jobs ran on the machine; sessions were serialized through a lock).",
        "",
    ]
    for case in ("aligo", "voyager", "uifo3"):
        if not report.get("difo", case, 100, "all"):
            continue
        h = headline(report, case)
        out += [f"## {h['label']}: all metrics", ""]
        rows = []
        for r in h["rows"]:
            label = r["label"] + (f" ({r['unit']})" if r["unit"] == "designs/s" else "")
            rows.append([label, *(show(r, r[tool]) for tool in TOOLS)])
        out += [table(["", *(NAMES[t] for t in TOOLS)], rows), ""]
        out += [
            f"{h['label']}, {h['points']} frequencies, {h['parameters'] or 0:.0f} optimized parameters, all threads. "
            "First result is the faster of a tool's paths; the tables below say which.",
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
        ("Peak memory, one evaluation", "eval_rss_mb", False),
    ):
        summary = ratio_summary(report, metric, higher)
        cells = []
        for other in ("differometor", "finesse"):
            s = summary.get(other)
            cells.append(f"{times(s['geomean'])} ({times(s['low'])} – {times(s['high'])}, {s['cases']} cases)" if s else "n/a")
        rows.append([label, *cells])
    out += [
        table(["difo against", "differometor 0.0.5", "Finesse 3.0.2"], rows),
        "",
        "Geometric mean over the cases at 100 points with all threads, and the range; above 1× difo is better. "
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
        "Process start to the first output of a fresh process: import, build, first evaluation (for differometor the "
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
        "Value and gradient of the mean log sensitivity with respect to every optimized parameter. difo and "
        "differometor: `jit(value_and_grad)`, warm. Finesse has no automatic differentiation; its column is a "
        "forward-difference gradient, N + 1 runs with one parameter changed in each, measured in full.",
        "",
        report.grid(report.gradient),
        "",
        "Compiling the gradient (first call minus a warm one), all threads:",
        "",
        report.grid(lambda c: seconds(c.get("grad_compile_s")), threads=("all",), points=[100]),
        "",
        "## Batched throughput",
        "",
        f"Designs per second for a batch of {method['batch']} designs, 100 points. difo and differometor: "
        "`jit(vmap(...))`. Finesse: the fastest of a loop over the designs, one `Series` of `Change` + `Xaxis` actions "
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
        "Peak resident set size of the process (`ru_maxrss`).",
        "",
        "### After warm evaluations",
        "",
        report.grid(lambda c: memory(c.get("eval_rss_mb")), threads=("all",)),
        "",
        "### After gradients",
        "",
        report.grid(lambda c: memory(c.get("grad_rss_mb")), threads=("all",)),
        "",
        f"### After a batch of {method['batch']} gradients (Finesse: evaluations)",
        "",
        report.grid(
            lambda c: memory(c.get("batch_grad_rss_mb", c.get("batch_rss_mb"))) if c.get("batch_grad_rss_mb", c.get("batch_rss_mb")) else report.missing(c, "batch"),
            threads=("all",),
            points=[100],
        ),
        "",
        "Finesse's process pool is not included in its number (the parent process only).",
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
        for tool in TOOLS:
            i = install.get(tool, {})
            big = ", ".join(f"{k} {v:.0f}" for k, v in list(i.get("largest_mb", {}).items())[:4])
            rows.append([NAMES[tool], f"`pip install {i.get('install')}`", f"{i.get('site_packages_mb', 0):.0f} MB", str(i.get("distributions")), big])
        out += [
            "## Install footprint",
            "",
            f"A fresh Python {method['python']} virtual environment per tool: size of `site-packages` (file sizes, bytecode "
            "caches excluded) and the number of installed distributions.",
            "",
            table(["tool", "installed with", "site-packages", "distributions", "largest (MB)"], rows),
            "",
        ]
        declared = install.get("finesse", {}).get("declared")
        if declared:
            out += [
                f"`pip install finesse==3.0.2` alone ({declared['site_packages_mb']:.0f} MB, {declared['distributions']} "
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
            for quantity, name in (("power", "carrier power"), ("signal", "signal transfer"), ("noise", "quantum noise"), ("sensitivity", "sensitivity")):
                rows.append([f"{C.LABELS[case]}", name, *(error(entry.get(tool, {}).get(quantity)) for tool in TOOLS)])
        out += [
            "## Accuracy",
            "",
            f"Largest relative deviation over {method['accuracy_points']} frequencies from the truth: Finesse's own carrier, "
            "signal and quantum-noise matrices solved in extended precision (double-double residual refinement, "
            "`finesse_reference`). The Finesse column is what Finesse itself prints (its KLU solve). Each tool's outputs "
            "come from its own environment through its default path. n/a: Finesse 3.0.2 has no balanced-homodyne noise "
            "detector, so it does not print the noise or the sensitivity of a homodyne readout.",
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
        "- **Same work.** Same frequencies (`Xaxis(fsig.f, \"log\", ...)` reproduces `numpy.logspace` to the last bit), same "
        "outputs (photodiode power, `pd1` signal, `qnoised`), same designs: every warm call and every design of a batch "
        "moves each optimized parameter by a relative 1e-6·u, from one seeded sequence shared by the three tools."
        + (f" The mean log sensitivity the tools return agrees to {error(checks.get('loss_agreement'))} (largest "
           "relative difference over the cases Finesse can print)." if checks.get("loss_agreement") is not None else ""),
        f"- **Fresh processes.** Every session is its own process in the tool's own virtual environment. Cold numbers "
        f"(import, build, first result, compile) are the median of {method['reps']} processes; warm numbers are the median "
        f"of at least {method['warm_reps']} calls in each process, then the median over the processes (batch sessions: "
        f"{method['batch_reps']} processes; a session longer than {method['slow_s']:.0f} s: {method['slow_reps']} processes, "
        "the count of every cell is in `compare.json`). One untimed process per environment runs first, so bytecode caches exist.",
        "- **Threads.** \"1 thread\" sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, "
        "`VECLIB_MAXIMUM_THREADS` to 1 and `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`; \"all threads\" sets nothing. "
        "macOS has no CPU affinity, so the CPU-seconds tables show what each process really used.",
        f"- **Limits.** A session that exceeds {method['rss_cap_gb']:g} GB of resident memory or {method['timeout_s'] / 60:.0f} "
        "minutes is stopped and reported as such; nothing is extrapolated.",
        "- **Defaults.** Every tool runs with its defaults; difo's are those of the commit named above.",
        "",
        "## Caveats",
        "",
        "- One machine (Apple silicon, macOS). Other agents' jobs ran on it during the measurement; the timed sessions "
        "were serialized through a lock, the rest of the load was not under control. Medians are reported, the raw "
        "per-process rows are in `compare.json`.",
        "- Finesse is a much broader tool (higher-order modes, RF modulation, control loops, a large component "
        "library). The comparison covers the plane-wave, audio-sideband physics the three tools share.",
        "- Finesse's \"first result\" builds the model through its Python API; parsing KatScript instead is the same model.",
        "- A balanced-homodyne readout (Voyager) has no quantum-noise detector in Finesse 3.0.2. Finesse is timed with "
        "one `qnoised` per homodyne photodiode there (two noise evaluations instead of one), and its noise and "
        "sensitivity are n/a in the accuracy table.",
        "- Finesse's finite-difference gradient is a timing equivalent, not an accuracy equivalent: with a relative "
        "step of 1e-6 it carries truncation and rounding error that automatic differentiation does not.",
        "- differometor's batch sessions build one dense system per design and frequency; where that exceeds the memory "
        "cap the cell says so, and the gradients table adds its one-by-one rate (1 / warm gradient time).",
        "- GPU paths exist in difo and differometor through JAX and were not measured (no supported GPU here).",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python scripts/compare.py envs     --root .compare     # venvs: this checkout, differometor==0.0.5, finesse==3.0.2",
        "python scripts/compare.py prepare  --root .compare     # Finesse models of the cases, checked against the translator",
        "python scripts/compare.py run      --root .compare     # all sessions (hours; resumable)",
        "python scripts/compare.py accuracy --root .compare",
        "python scripts/compare.py report   --root .compare --out results --docs docs/benchmarks.md --readme README.md",
        "```",
        "",
        "`uv` creates the environments. `run --tools difo` measures this package again and keeps the other columns.",
        "",
    ]
    return "\n".join(out)


def show(row, value):
    """A headline value in the unit of its row."""
    if value is None:
        return "n/a"
    unit = row["unit"]
    if unit == "s":
        return seconds(value)
    if unit == "ms":
        return millis(value)
    if unit == "MB":
        return memory(value)
    if unit == "relative":
        return error(value)
    return f"{value:.0f}" if unit == "" else rate(value)


README_ROWS = (
    ("import", "Import"),
    ("build", "Model build"),
    ("first_result", "Time to first result"),
    ("warm_eval", "Warm evaluation"),
    ("gradient", "Value and gradient, {parameters} parameters"),
    ("batch", "Batched evaluations, designs per second"),
    ("batch_gradient", "Batched gradients, designs per second"),
    ("memory_eval", "Peak memory, evaluations"),
    ("memory_gradient", "Peak memory, gradients"),
    ("cpu_first", "CPU seconds to first result"),
    ("install_size", "Install size (fresh venv)"),
    ("accuracy", "Largest sensitivity error"),
)
README_FEATURES = (
    "Reverse-mode automatic differentiation",
    "`jit` / `vmap` batching of designs",
    "GPU",
    "Native compiled kernel",
    "Balanced-homodyne quantum noise",
    "Higher-order spatial modes, RF modulation, locks, control loops",
)


def readme_block(data, docs="docs/benchmarks.md"):
    """The README's comparison: every metric on aLIGO, and the features that differ."""
    h = data["headline"]["aligo"]
    by_id = {row["id"]: row for row in h["rows"]}
    rows = []
    for key, label in README_ROWS:
        row = by_id[key]
        cells = [show(row, row[tool]) for tool in TOOLS]
        if key == "gradient" and row["finesse"] is not None:
            cells[2] += " ¹"
        if key == "batch_gradient":
            cells[2] = "n/a ¹"
        rows.append([label.format(parameters=f"{h['parameters']:.0f}"), *cells])
    m, versions = data["machine"], data["versions"]
    install = data.get("install", {})
    dists = " / ".join(str(install.get(tool, {}).get("distributions", "?")) for tool in TOOLS)
    feature_rows = [
        [f["feature"], f["difo"], f["differometor"], f["finesse"]]
        for f in data["features"]
        if f["feature"] in README_FEATURES
    ]
    return "\n".join(
        [
            table(["", "difo", "differometor 0.0.5", "Finesse 3.0.2"], rows),
            "",
            f"aLIGO, {h['points']} frequencies, on an {m.get('cpu')} (CPU, all threads), Python "
            f"{versions['difo'].get('python')}, JAX {versions['difo'].get('jax')}; every tool in its own fresh "
            "environment and a fresh process, medians. First result is process start to the first output. "
            "Sensitivity error is the largest relative deviation, over aLIGO's strain and laser-amplitude readouts, "
            "from Finesse's own matrices solved in extended precision. "
            f"The installs bring {dists} distributions.",
            "",
            "¹ Finesse has no automatic differentiation: its gradient is forward differences, one run per parameter "
            "plus one.",
            "",
            table(["", "difo", "differometor 0.0.5", "Finesse 3.0.2"], feature_rows),
            "",
            "Voyager, Fabry–Pérot, Michelson and random UIFO grids up to 4×4, 1000-point grids, one thread against "
            f"all threads, CPU seconds, the method and the caveats: [{docs}]({docs}).",
        ]
    )


def inject(path, name, text):
    """Replace what stands between the markers ``<!-- compare:name:begin/end -->`` in a file."""
    begin, end = f"<!-- compare:{name}:begin -->", f"<!-- compare:{name}:end -->"
    with open(path) as handle:
        content = handle.read()
    if begin not in content or end not in content:
        return False
    head, rest = content.split(begin, 1)
    tail = rest.split(end, 1)[1]
    with open(path, "w") as handle:
        handle.write(f"{head}{begin}\n{text.strip()}\n{end}{tail}")
    return True


def demote(text):
    """The page as a section of another page: every heading one level down."""
    return "\n".join("#" + line if line.startswith("#") else line for line in text.splitlines())


def write(args):
    root = os.path.abspath(args.root)
    cells, labels = collect(root, args.label or None, args.batch)

    def load(name, default=None):
        path = os.path.join(root, name)
        return json.load(open(path)) if os.path.exists(path) else (default if default is not None else {})

    probes = {tool: load(f"probe-{tool}.json") for tool in TOOLS}
    accuracy = {
        case: {tool: row[tool] for tool in TOOLS if tool in row}
        for case, row in load("accuracy.json").items()
    }
    raw = {}
    for tool in TOOLS:
        path = os.path.join(root, "raw", f"{tool}.jsonl")
        if os.path.exists(path):
            with open(path) as handle:
                raw[tool] = [row for row in map(json.loads, handle) if row["label"] == labels[tool]]
    machine = next((p["machine"] for p in probes.values() if "machine" in p), {})
    data = dict(
        date=datetime.datetime.now().isoformat(timespec="seconds"),
        machine=machine,
        labels=labels,
        versions={tool: {k: v for k, v in p.items() if k not in ("machine", "executable", "module_file")} for tool, p in probes.items()},
        method=dict(
            python="3.12",
            reps=args.reps,
            batch_reps=args.batch_reps,
            slow_s=args.slow,
            slow_reps=args.slow_reps,
            warm_reps=args.warm_reps,
            batch=args.batch,
            rss_cap_gb=args.rss_cap,
            timeout_s=args.timeout,
            accuracy_points=args.accuracy_points,
            threads={"1": "OMP/OPENBLAS/MKL/VECLIB_NUM_THREADS=1, XLA_FLAGS=--xla_cpu_multi_thread_eigen=false", "all": "defaults"},
        ),
        cases={case: dict(label=C.LABELS[case], sweep=list(C.CASES[case][3])) for case in C.CASES},
        install=load("envs.json"),
        accuracy=accuracy,
        cells=cells,
    )
    # the three tools computed the same number: mean log sensitivity at the built design
    worst = None
    for case in C.CASES:
        for points in (100, 1000):
            losses = [cells.get(f"{tool}|{case}|{points}|all", {}).get("loss") for tool in TOOLS]
            printable = cells.get(f"finesse|{case}|{points}|all", {}) and not any(
                r.get("sensitivity_printable") is False for r in raw.get("finesse", []) if r["case"] == case
            )
            losses = [v for v, tool in zip(losses, TOOLS) if v is not None and (tool != "finesse" or printable)]
            if len(losses) > 1:
                spread = (max(losses) - min(losses)) / abs(losses[0])
                worst = spread if worst is None else max(worst, spread)
    data["checks"] = dict(loss_agreement=worst)
    report = Report(data)
    data["headline"] = {case: headline(report, case) for case in ("aligo", "voyager", "uifo3") if report.get("difo", case, 100, "all")}
    data["features"] = [dict(feature=row[0], difo=row[1], differometor=row[2], finesse=row[3]) for row in features(data)]
    data["ratios"] = {
        metric: ratio_summary(report, metric, higher)
        for metric, higher in (("first_s", False), ("eval_ms", False), ("grad_ms", False), ("batch_per_s", True), ("batch_grad_per_s", True))
    }
    out = os.path.abspath(args.out or root)
    os.makedirs(out, exist_ok=True)
    intro = (
        "difo against [differometor](https://github.com/artificial-scientist-lab/Differometor) 0.0.5 and "
        "[Finesse](https://finesse.ifosim.org) 3.0.2 on the same machine: the same interferometers, the same "
        "frequencies, a fresh process and a fresh virtual environment per tool. `scripts/compare.py` measured and "
        "wrote this section; none of its numbers is typed by hand."
    )
    text = page(data, "difo, differometor and Finesse 3 compared", intro)
    with open(os.path.join(out, "REPORT.md"), "w") as handle:
        handle.write(text)
    with open(os.path.join(out, "headline.json"), "w") as handle:
        json.dump(dict(data["headline"], ratios=data["ratios"], machine=machine, labels=labels, date=data["date"]), handle, indent=1)
    with open(os.path.join(out, "compare.json"), "w") as handle:
        json.dump(dict(data, raw=raw), handle, indent=1)
    if args.docs and not inject(args.docs, "page", demote(text)):
        with open(args.docs, "w") as handle:
            handle.write(text)
    if args.readme and "aligo" in data["headline"]:
        if not inject(args.readme, "readme", readme_block(data)):
            raise SystemExit(f"{args.readme} has no <!-- compare:readme:begin/end --> markers")
    print(f"wrote {out}/compare.json, headline.json, REPORT.md" + "".join(f", {p}" for p in (args.docs, args.readme) if p))
