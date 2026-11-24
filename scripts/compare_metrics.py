"""Aggregate raw benchmark samples and format comparison tables."""

from __future__ import annotations

import json
import math
import os
import statistics

import compare_cases as C

TOOLS = ("difo", "differometor", "finesse")
NAMES = {"difo": "difo", "differometor": "differometor 0.0.5", "finesse": "Finesse 3.0.2"}
THREADS = ("1", "all")


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def read_rows(root, tool, label=None):
    path = os.path.join(root, "raw", f"{tool}.jsonl")
    if not os.path.exists(path):
        return [], None
    with open(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    label = label or (rows[-1]["label"] if rows else None)
    return [r for r in rows if r["label"] == label], label


def cell(rows, tool, batch, reps, batch_reps):
    """Every reported number of one (tool, case, points, threads)."""
    kinds = {kind: [r for r in rows if r["kind"] == kind] for kind in ("eager", "jit", "batch", "batch-jax")}
    good = {kind: [r for r in found if "error" not in r] for kind, found in kinds.items()}

    def phase(found, name, field):
        return med([r["phases"][name][field] for r in found if name in r.get("phases", {})])

    def warm(found, name, field="ms"):
        return med([r[name][field] for r in found if name in r])

    out = dict(
        processes={kind: len(found) for kind, found in good.items() if kinds[kind]},
        errors={kind: found[-1]["error"] for kind in kinds if (found := [r for r in kinds[kind] if "error" in r])},
        parameters=med([r.get("parameters") for r in rows]),
        load1=med([r.get("load1") for r in rows]),
    )
    eager = good["eager"] if len(good["eager"]) >= reps else []
    jit = good["jit"] if len(good["jit"]) >= reps else []
    batched = good["batch"] if len(good["batch"]) >= batch_reps else []
    batched_jax = good["batch-jax"] if len(good["batch-jax"]) >= batch_reps else []
    out["loss"] = med([r.get("loss") for r in eager or jit])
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
        rss = {k: phase(paths[k], source, "peak_rss_mb") for k in known}
        lean = min(rss, key=rss.get)
        out[f"{key}_rss_mb"] = rss[lean]
        out[f"{key}_rss_path"] = lean
        if key == "first":
            out["first_cpu_s"] = phase(paths[path], "first", "cpu_since_start_s")
            out["first_samples_s"] = sorted(
                r["phases"]["first"]["since_start_s"] for r in paths[path] if "first" in r["phases"]
            )
        else:
            out["eval_cpu_ms"] = warm(paths[path], "warm", "cpu_ms")
            out["eval_samples_ms"] = sorted(r["warm"]["ms"] for r in paths[path] if "warm" in r)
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
            out["batch_rss_mb"] = phase(batched, f"batch_{best}", "peak_rss_mb")
        failed = [r["batch_series_error"] for r in batched if "batch_series_error" in r]
        if failed:
            out["batch_series_error"] = failed[0]
    else:
        gradients = {k: warm(v, "grad") for k, v in paths.items() if warm(v, "grad") is not None}
        if gradients:
            path = min(gradients, key=gradients.get)
            rss = {k: phase(paths[k], "grad", "peak_rss_mb") for k in gradients}
            lean = min(rss, key=rss.get)
            selected = paths[path]
            out.update(
                grad_ms=gradients[path],
                grad_cpu_ms=warm(selected, "grad", "cpu_ms"),
                grad_compile_s=phase(jit, "grad_first", "wall_s"),
                grad_method="JAX reverse-mode autodiff" if path == "jit" else "native adjoint",
                grad_path=path,
                grad_by_path=gradients,
                grad_rss_mb=rss[lean],
                grad_rss_path=lean,
                grad_samples_ms=sorted(r["grad"]["ms"] for r in selected if "grad" in r),
            )
        paths = {"jax": batched} if tool == "differometor" else {"native": batched, "jax": batched_jax}
        for name in ("batch", "batch_grad"):
            timings = {k: warm(v, name) for k, v in paths.items() if warm(v, name) is not None}
            if timings:
                path = min(timings, key=timings.get)
                rss = {k: phase(paths[k], name, "peak_rss_mb") for k in timings}
                lean = min(rss, key=rss.get)
                out[f"{name}_per_s"] = batch / timings[path] * 1e3
                out[f"{name}_by_path"] = {k: batch / v * 1e3 for k, v in timings.items()}
                out[f"{name}_cpu_ms"] = warm(paths[path], name, "cpu_ms")
                out[f"{name}_path"] = path
                out[f"{name}_rss_mb"] = rss[lean]
                out[f"{name}_rss_path"] = lean
        if tool == "difo" and batched:
            out["batch_chunk"] = med([r.get("batch_chunk") for r in batched])
        flags = [r.get("native_kernel_loaded") for r in eager]
        if tool == "difo" and flags:
            out["native_eager"] = all(flags)
            out["native_jit"] = all(r.get("native_kernel_loaded") for r in jit) if jit else None
            out["jax_free_eager"] = not any(r.get("jax_imported") for r in eager)
    return {k: v for k, v in out.items() if v is not None}


def collect(root, label, batch, reps, batch_reps):
    cells, labels = {}, {}
    for tool in TOOLS:
        rows, labels[tool] = read_rows(root, tool, label if tool == "difo" else None)
        keys = sorted({(r["case"], r["points"], r["threads"]) for r in rows})
        for case, points, threads in keys:
            found = [r for r in rows if (r["case"], r["points"], r["threads"]) == (case, points, threads)]
            cells[f"{tool}|{case}|{points}|{threads}"] = dict(
                tool=tool, case=case, points=points, threads=threads, **cell(found, tool, batch, reps, batch_reps)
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
    return f"{sig(value / 1024)} GiB" if value >= 1024 else f"{value:.0f} MiB"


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
            cap = reason.split(" GB memory cap")[0].removeprefix("exceeded the ")
            return f"> {cap} GiB"
        if "timeout" in reason:
            return f"> {self.data['method']['timeout_s'] / 60:.0f} min"
        if reason == "worker exited with status -9 and no result":
            return "killed (SIGKILL)"
        return "failed"

    def first(self, c):
        if "first_s" not in c:
            return self.missing(c, "eager" if c.get("errors", {}).get("eager") else "jit")
        return seconds(c["first_s"]) + ("" if c["tool"] == "finesse" else f" ({c['first_path']})")

    def evaluation(self, c):
        if "eval_ms" not in c:
            return self.missing(c, "eager" if c.get("errors", {}).get("eager") else "jit")
        return millis(c["eval_ms"]) + ("" if c["tool"] == "finesse" else f" ({c['eval_path']})")

    def gradient(self, c):
        if "grad_ms" not in c:
            return self.missing(c, "jit" if c["tool"] != "finesse" else "eager")
        if c["tool"] == "finesse":
            return f"{millis(c['grad_ms'])} ({c['grad_runs']} runs)"
        path = c.get("grad_path")
        return millis(c["grad_ms"]) + (f" ({'native' if path == 'eager' else path})" if path else "")

    def batch(self, c):
        if "batch_per_s" not in c:
            return self.missing(c, "batch")
        path = c.get("batch_path")
        return rate(c["batch_per_s"]) + (f" ({path})" if path else "")

    def batch_grad(self, c):
        if c["tool"] == "finesse":
            return "n/a" if "grad_ms" not in c else f"{rate(1e3 / c['grad_ms'])} (finite differences)"
        if "batch_grad_per_s" in c:
            path = c.get("batch_grad_path")
            return rate(c["batch_grad_per_s"]) + (f" ({path})" if path else "")
        sequential = f"; {rate(1e3 / c['grad_ms'])} one by one" if "grad_ms" in c else ""
        return self.missing(c, "batch") + sequential


def ratio_summary(report, metric, higher=False, threads="all", points=100):
    """Geometric mean (and range) over the cases of how much better difo is than each tool."""
    out = {}
    for other in ("differometor", "finesse"):
        ratios = []
        for case in report.cases:
            a, b = (
                report.get("difo", case, points, threads).get(metric),
                report.get(other, case, points, threads).get(metric),
            )
            if a and b:
                ratios.append(a / b if higher else b / a)
        if ratios:
            out[other] = dict(
                geomean=math.exp(sum(map(math.log, ratios)) / len(ratios)),
                low=min(ratios),
                high=max(ratios),
                cases=len(ratios),
            )
    return out
