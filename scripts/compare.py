"""This package against differometor 0.0.5 and Finesse 3, on one machine, in every metric.

    python scripts/compare.py envs      --root DIR            # three fresh venvs + install footprint
    python scripts/compare.py prepare   --root DIR            # the Finesse model of every case, checked
    python scripts/compare.py run       --root DIR            # the timed sessions, a fresh process each
    python scripts/compare.py accuracy  --root DIR            # every tool against extended-precision truth
    python scripts/compare.py report    --root DIR --out OUT  # compare.json, REPORT.md, the docs page

``DIR`` holds the environments and the raw rows (``raw/<tool>.jsonl``, one line per process), so a
run can be interrupted and continued, and one tool can be measured again without the others
(``run --tools difo --label <commit>`` after a change of this package).  The driver itself needs
NumPy for the case definitions. ``uv`` creates the environments.

What is measured, per tool, case, grid (100 and 1000 points) and thread setting (1 / all):

eager    import -> build -> first output -> warm evaluations (a new design each).  Finesse:
         ``model.run(Xaxis(...))``; then a forward-difference gradient, N + 1 runs.
jit      difo and differometor: the first jitted output, warm jitted evaluations, then
         ``jit(value_and_grad)`` of the mean log sensitivity.
batch    128 designs: ``jit(vmap(...))`` forward and value_and_grad; Finesse: a loop over the
         designs, one ``Series`` of ``Change`` + ``Xaxis`` where Finesse allows it, and a process
         pool (all-threads setting only).

Every phase records wall time, CPU time of the process and its peak RSS.  Cold numbers are the
median across fresh processes. Warm numbers are the median of at least five calls in each
process, then the median across processes.  See docs/benchmarks.md for the method.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WORKER = os.path.join(HERE, "compare_worker.py")
sys.path.insert(0, HERE)

TOOLS = ("difo", "differometor", "finesse")
NAMES = {"difo": "difo", "differometor": "differometor 0.0.5", "finesse": "Finesse 3.0.2"}
KINDS = {
    "difo": ("eager", "jit", "batch", "batch-jax"),
    "differometor": ("eager", "jit", "batch"),
    "finesse": ("eager", "batch"),
}
BATCH_KINDS = ("batch", "batch-jax")
SPECS = {"differometor": ["differometor==0.0.5"], "finesse": ["finesse==3.0.2"]}
PYTHON = "3.12"
LOCK = "/tmp/feyer-bench.lock"
# One thread: the switches each numerical runtime reads (BLAS, OpenMP, XLA's Eigen pool; this
# package's kernel follows the XLA and OpenMP ones).  macOS has no CPU affinity, so the CPU
# seconds next to every wall time show what a process really used.
ONE_THREAD = {
    "DIFO_NATIVE_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
}


# --------------------------------------------------------------------------------------
# Environments
# --------------------------------------------------------------------------------------
def sh(*command, **kwargs):
    return subprocess.run(command, capture_output=True, text=True, **kwargs)


def env_python(root, name):
    return os.path.join(root, "envs", name, "bin", "python")


def footprint(root, name):
    """Size of the environment's site-packages (file sizes, without bytecode caches) and its
    distributions."""
    base = os.path.join(root, "envs", name, "lib")
    site = os.path.join(base, os.listdir(base)[0], "site-packages")
    total, parts, files = 0, {}, 0
    for folder, _, names in os.walk(site):
        if "__pycache__" in folder:
            continue
        top = os.path.relpath(folder, site).split(os.sep)[0]
        for file in names:
            size = os.lstat(os.path.join(folder, file)).st_size
            total += size
            files += 1
            parts[top] = parts.get(top, 0) + size
    distributions = sorted(d.rsplit("-", 1)[0] for d in os.listdir(site) if d.endswith(".dist-info"))
    largest = sorted(parts.items(), key=lambda item: -item[1])[:8]
    return dict(
        site_packages_mb=total / 2**20,
        files=files,
        distributions=len(distributions),
        names=distributions,
        largest_mb={k: round(v / 2**20, 1) for k, v in largest},
    )


def make_env(root, name, specs, fresh):
    path = os.path.join(root, "envs", name)
    if fresh and os.path.exists(path):
        import shutil

        shutil.rmtree(path)
    if not os.path.exists(path):
        done = sh("uv", "venv", "--python", PYTHON, path)
        if done.returncode:
            raise SystemExit(done.stderr)
        done = sh("uv", "pip", "install", "--python", env_python(root, name), *specs)
        if done.returncode:
            raise SystemExit(done.stderr)
    return path


def envs(args):
    """Create the environments and record what an installation of each tool brings along."""
    root = os.path.abspath(args.root)
    os.makedirs(os.path.join(root, "envs"), exist_ok=True)
    difo = [os.path.abspath(args.difo)]
    out = {}
    installations = (
        ("difo", difo),
        ("difo-jax", [difo[0] + "[jax]"]),
        ("differometor", SPECS["differometor"]),
        ("finesse", SPECS["finesse"]),
    )
    for name, specs in installations:
        make_env(root, name, specs, args.fresh)
        out[name] = dict(install=" ".join(s.replace(difo[0], ".") for s in specs), **footprint(root, name))
    # Finesse 3.0.2 imports IPython without declaring it: record the declared installation,
    # then add what the import needs.
    check = sh(env_python(root, "finesse"), "-c", "import finesse")
    if check.returncode:
        missing = check.stderr.strip().splitlines()[-1]
        if "No module named 'IPython'" not in missing:
            raise SystemExit(check.stderr)
        out["finesse"] = dict(
            install="finesse==3.0.2 ipython",
            declared=dict(out["finesse"], import_error=missing),
        )
        sh("uv", "pip", "install", "--python", env_python(root, "finesse"), "ipython", check=True)
        out["finesse"].update(footprint(root, "finesse"))
    make_env(root, "tools", [*SPECS["finesse"], "ipython", *difo], args.fresh)
    with open(os.path.join(root, "envs.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    for name, row in out.items():
        print(
            f"{name:13s} {row['site_packages_mb']:7.0f} MB  {row['distributions']:3d} distributions  ({row['install']})"
        )


# --------------------------------------------------------------------------------------
# Running one worker process
# --------------------------------------------------------------------------------------
def tool_env(args, tool, threads="all"):
    """Interpreter and environment of a tool's worker."""
    root = os.path.abspath(args.root)
    env = {k: v for k, v in os.environ.items() if k not in ONE_THREAD and k != "PYTHONPATH"}
    if threads == "1":
        env.update(ONE_THREAD)
    return env_python(root, tool), env


def stop_group(process):
    """Terminate the measured worker and any pool processes it started."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def worker(args, tool, mode, *options, threads="all", timeout=None, rss_cap_gb=None, locked=False):
    """Run ``compare_worker.py`` in the tool's environment.  Returns the ``ROW`` it printed, or a
    row with ``error`` (and the phases reached) when it failed, timed out or outgrew the RSS cap."""
    python, env = tool_env(args, tool, threads)
    name = "difo" if tool in ("tools", "difo-jax") else tool
    command = [python, WORKER, mode, "--tool", name, *map(str, options)]
    lock = open(LOCK, "a") if locked else None
    if lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # the lock `lockf -k /tmp/feyer-bench.lock` takes
    process = None
    try:
        load = os.getloadavg()[0]
        started = time.time()
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True
        )
        lines, errors, state = [], [], dict(peak=0, reason=None)

        def watch():
            while process.poll() is None:
                rss = sh("ps", "-o", "rss=", "-p", str(process.pid)).stdout.strip()
                if rss.isdigit():
                    state["peak"] = max(state["peak"], int(rss) / 2**20)
                    if rss_cap_gb and int(rss) / 2**20 > rss_cap_gb:
                        state["reason"] = f"exceeded the {rss_cap_gb:g} GB memory cap"
                        stop_group(process)
                if timeout and time.time() - started > timeout:
                    state["reason"] = f"timeout after {timeout:.0f} s"
                    stop_group(process)
                time.sleep(0.5)

        threading.Thread(target=watch, daemon=True).start()
        drain = threading.Thread(target=lambda: errors.extend(process.stderr), daemon=True)
        drain.start()
        for line in process.stdout:
            lines.append(line)
        process.wait()
        drain.join(timeout=5)
    finally:
        if process is not None and process.poll() is None:
            stop_group(process)
            process.wait()
        if lock:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    rows = [json.loads(line[4:]) for line in lines if line.startswith("ROW ")]
    if rows and process.returncode == 0 and not state["reason"]:
        row = rows[-1]
    else:
        phases = {}
        for line in lines:
            if line.startswith("MARK "):
                phases.update(json.loads(line[5:]))
        tail = "".join(errors).strip().splitlines()[-1:]
        failure = tail[0][:300] if tail else f"worker exited with status {process.returncode} and no result"
        row = dict(error=state["reason"] or failure, phases=phases)
    row.update(
        load1=round(load, 2),
        wall_s=round(time.time() - started, 2),
        watched_rss_gb=round(state["peak"], 2),
        rss_cap_gb=rss_cap_gb,
        started_at=datetime.datetime.fromtimestamp(started).astimezone().isoformat(timespec="seconds"),
    )
    return row


def git_head(path):
    done = sh("git", "-C", path, "rev-parse", "--short", "HEAD")
    dirty = sh("git", "-C", path, "status", "--porcelain", "--untracked-files=no").stdout.strip()
    return done.stdout.strip() + ("+dirty" if dirty else "") if done.returncode == 0 else "unknown"


def machine():
    def sysctl(key):
        return sh("sysctl", "-n", key).stdout.strip()

    out = dict(platform=platform.platform(), machine=platform.machine(), cpus=os.cpu_count())
    if sys.platform == "darwin":
        out.update(
            cpu=sysctl("machdep.cpu.brand_string"),
            performance_cores=int(sysctl("hw.perflevel0.physicalcpu") or 0),
            efficiency_cores=int(sysctl("hw.perflevel1.physicalcpu") or 0),
            memory_gb=round(int(sysctl("hw.memsize")) / 2**30),
            os="macOS " + sh("sw_vers", "-productVersion").stdout.strip(),
        )
    else:
        with open("/proc/cpuinfo") as handle:
            models = [line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")]
        with open("/proc/meminfo") as handle:
            out["memory_gb"] = round(int(handle.readline().split()[1]) / 2**20)
        out.update(cpu=models[0] if models else platform.processor(), os=platform.platform())
    return out


def prepare(args):
    """Write the Finesse recipe of every case with the tools environment, and check each one."""
    import compare_cases as C

    root = os.path.abspath(args.root)
    os.makedirs(os.path.join(root, "recipes"), exist_ok=True)
    out = {}
    for case in args.cases or C.CASES:
        row = worker(args, "tools", "recipe", "--case", case, "--out", os.path.join(root, "recipes", f"{case}.json"))
        out[case] = row
        print(case, json.dumps(row), flush=True)
        if not (row.get("same_model") and row.get("same_x0")):
            raise SystemExit(f"{case}: the recipe does not reproduce finesse_reference.to_finesse")
    with open(os.path.join(root, "prepare.json"), "w") as handle:
        json.dump(out, handle, indent=1)


# --------------------------------------------------------------------------------------
# The timed sessions
# --------------------------------------------------------------------------------------
def raw_path(root, tool):
    return os.path.join(root, "raw", f"{tool}.jsonl")


def read_raw(root, tool):
    path = raw_path(root, tool)
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def labels(args):
    """What identifies the measured code of each tool: this package's commit, or the version."""
    return dict(difo=args.label or git_head(args.difo), differometor="0.0.5", finesse="3.0.2")


def hit_limit(row):
    error = row["error"]
    return (
        error.startswith(("exceeded the ", "timeout after "))
        or error == f"worker exited with status {-signal.SIGKILL} and no result"
    )


def run(args):
    import compare_cases as C

    root = os.path.abspath(args.root)
    os.makedirs(os.path.join(root, "raw"), exist_ok=True)
    label = labels(args)
    done, capped, failed = {}, set(), set()
    for tool in args.tools:
        info = worker(args, tool, "probe", locked=not args.no_lock)  # also warms the import caches of the environment
        info.update(label=label[tool], machine=machine(), date=datetime.datetime.now().isoformat(timespec="seconds"))
        with open(os.path.join(root, f"probe-{tool}.json"), "w") as handle:
            json.dump(info, handle, indent=1)
        print(tool, json.dumps(info), flush=True)
        if "error" in info:
            raise SystemExit(f"{tool}: the environment does not work")
        if tool == "difo" and (info.get("native_kernel") is not True or "differometor" in info):
            raise SystemExit("difo: expected the standalone wheel with its native kernel")
        if tool == "difo":
            if "jax" in info:
                raise SystemExit("difo: the core environment includes JAX. Recreate it with envs --fresh.")
            if any(kind in args.kinds for kind in ("jit", "batch-jax")):
                extra = worker(args, "difo-jax", "probe", locked=not args.no_lock)
                if "jax" not in extra or "error" in extra or extra.get("native_kernel") is not True:
                    raise SystemExit(f"difo[jax]: the JAX environment does not work: {extra}")
                info["jax_extra"] = extra
                with open(os.path.join(root, "probe-difo.json"), "w") as handle:
                    json.dump(info, handle, indent=1)
        for row in read_raw(root, tool):
            if row["label"] == label[tool]:
                key = (tool, row["case"], row["points"], row["threads"], row["kind"])
                if "error" not in row:
                    done[key] = done.get(key, 0) + 1
                elif hit_limit(row):
                    capped.add(key)
    cells = [
        (case, points, threads) for points in args.points for case in args.cases or C.CASES for threads in args.threads
    ]
    for case, points, threads in cells:
        for rep in range(max(args.reps, args.batch_reps)):
            for tool in args.tools:
                for kind in KINDS[tool]:
                    if kind not in args.kinds or (kind in BATCH_KINDS and points not in args.batch_points):
                        continue
                    if f"{tool}:{kind}:{points}" in args.skip:
                        continue
                    key = (tool, case, points, threads, kind)
                    wanted = args.batch_reps if kind in BATCH_KINDS else args.reps
                    if key in capped or key in failed or done.get(key, 0) >= wanted or rep >= wanted:
                        continue
                    options = ["--case", case, "--points", points, "--kind", kind, "--batch", args.batch]
                    options += ["--reps", args.warm_reps, "--budget", args.budget]
                    if tool == "finesse":
                        options += ["--recipes", os.path.join(root, "recipes")]
                        options += ["--gradient"] if kind == "eager" else []
                        options += ["--pool", os.cpu_count()] if kind == "batch" and threads == "all" else []
                    if tool == "difo" and kind == "eager":
                        options += ["--gradient"]
                    row = worker(
                        args,
                        "difo-jax" if tool == "difo" and kind in ("jit", "batch-jax") else tool,
                        "session",
                        *options,
                        threads=threads,
                        timeout=args.timeout,
                        rss_cap_gb=args.rss_cap,
                        locked=not args.no_lock,
                    )
                    row.update(tool=tool, label=label[tool], case=case, points=points, threads=threads, kind=kind)
                    with open(raw_path(root, tool), "a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    brief = row.get("error") or ", ".join(
                        f"{name} {phase['wall_s']:.3g}s" for name, phase in row["phases"].items()
                    )
                    print(f"{tool:12s} {case:14s} {points:5d} {threads:>3s} {kind:5s} #{rep}: {brief}", flush=True)
                    if "error" not in row:
                        done[key] = done.get(key, 0) + 1
                    elif hit_limit(row):
                        capped.add(key)
                    else:
                        failed.add(key)
    if failed:
        raise SystemExit(f"{len(failed)} sessions failed. See the raw rows for details. A resumed run retries them.")


def accuracy(args):
    """Each tool's outputs (its own environment, its default path) against Finesse's matrices
    solved in extended precision."""
    import compare_cases as C

    root = os.path.abspath(args.root)
    folder = os.path.join(root, "accuracy")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(root, "accuracy.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    label = labels(args)
    for case in args.cases or [c for c in C.CASES if not c.endswith("-tuning")]:
        entry = out.setdefault(case, {})
        common = ["--case", case, "--points", args.accuracy_points]
        target = os.path.join(folder, f"truth-{case}.npz")
        row = worker(args, "tools", "truth", *common, "--out", target, locked=not args.no_lock)
        if "error" in row:
            raise SystemExit(f"{case}: reference solver failed: {row['error']}")
        entry["truth"] = row
        for tool in args.tools:
            options = [*common, "--out", os.path.join(folder, f"{tool}-{case}.npz")]
            if tool == "finesse":
                options += ["--recipes", os.path.join(root, "recipes")]
            row = worker(args, tool, "outputs", *options, locked=not args.no_lock)
            if "error" in row:
                raise SystemExit(f"{case}: {tool} outputs failed: {row['error']}")
        judged = worker(args, "tools", "judge", "--case", case, "--folder", folder, "--tools", *args.tools)
        if "error" in judged or any(tool not in judged for tool in args.tools):
            raise SystemExit(f"{case}: accuracy comparison failed: {judged}")
        for tool in args.tools:
            entry[tool] = dict(judged[tool], label=label[tool])
        print(case, json.dumps({k: v for k, v in entry.items() if k != "truth"}), flush=True)
        with open(path, "w") as handle:
            json.dump(out, handle, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("envs", "prepare", "run", "accuracy", "report"))
    parser.add_argument("--root", default=".compare", help="folder of the environments and the raw rows")
    parser.add_argument("--difo", default=REPO, help="envs: what to install as this package (a checkout or a wheel)")
    parser.add_argument("--fresh", action="store_true", help="envs: delete and recreate existing environments")
    parser.add_argument("--label", default="", help="name of this package's measured state (default: its commit)")
    parser.add_argument("--tools", nargs="+", default=list(TOOLS), choices=TOOLS)
    parser.add_argument("--cases", nargs="+", default=[])
    parser.add_argument("--points", nargs="+", type=int, default=[100, 1000])
    parser.add_argument("--batch-points", nargs="+", type=int, default=[100])
    parser.add_argument("--kinds", nargs="+", default=["eager", "jit", *BATCH_KINDS])
    parser.add_argument("--threads", nargs="+", default=["1", "all"], choices=("1", "all"))
    parser.add_argument("--reps", type=int, default=5, help="fresh processes per eager and jit cell")
    parser.add_argument("--batch-reps", type=int, default=5, help="fresh processes per batch cell")
    parser.add_argument("--warm-reps", type=int, default=5, help="least number of warm calls in a process")
    parser.add_argument("--budget", type=float, default=2.0, help="seconds of further warm calls (up to 25)")
    parser.add_argument(
        "--skip",
        nargs="*",
        default=["differometor:eager:1000"],
        help="tool:kind:points sessions to leave out (default: differometor's un-jitted call on the long grid; "
        "its jitted call is the faster path in every case measured at 100 points)",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--rss-cap", type=float, default=24.0, help="GB of resident memory a session may use")
    parser.add_argument("--no-lock", action="store_true", help=f"do not serialize sessions through {LOCK}")
    parser.add_argument("--accuracy-points", type=int, default=9)
    parser.add_argument("--out", default="", help="report: folder of compare.json and REPORT.md")
    parser.add_argument("--docs", default="", help="report: also write the documentation page here")
    args = parser.parse_args()
    if args.command == "report":
        import compare_report

        compare_report.write(args)
    else:
        globals()[args.command](args)


if __name__ == "__main__":
    main()
