"""Time two independently built source trees using one evaluator and identical inputs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import counters, stats


def _arrays(value):
    if isinstance(value, (tuple, list)):
        for element in value:
            yield from _arrays(element)
    elif hasattr(value, "propagate"):
        # Compare the prepared channel through its action, independent of storage.
        ket = np.arange(1, value.dimension + 1, dtype=float)
        yield value.propagate(np.outer(ket, ket) / (ket @ ket), 0.25)
    else:
        yield np.asarray(value)


def worker(root, name, blocks, label):
    import difo
    from difo import _autotune, _native

    from . import workloads
    from .accuracy_gate import output_digest, verify_sources

    if Path(difo.__file__).resolve().parent != root / "src/difo" or not _native.available():
        raise RuntimeError(f"Wrong source or native kernel for {root}")
    # Historical baselines predate the source ID. Every new kernel must match its tree.
    identified = "difo_source_sha256" in (root / "src/difo/_native_src/abi.cpp").read_text()
    native_source = verify_sources() if label == "B" or identified else None
    w = next(w for w in workloads.catalog() if w.name == name)
    difo.configure(threads=w.threads, device="cpu")
    fn, ring = w.make_ring(blocks * 2 * w.inner_reps)
    if len(ring) < blocks * 2 * w.inner_reps + 2:
        raise ValueError("Benchmark requires distinct inputs for each call")
    for arg in ring[-2:]:
        fn(arg)
    native = name.startswith(("aligo_", "voyager_"))
    binary = Path(_native._library()._name)
    source = hashlib.sha256()
    for path in sorted((root / "src/difo").rglob("*.py")):
        source.update(str(path.relative_to(root)).encode())
        source.update(path.read_bytes())
    print(
        json.dumps(
            {
                "binary": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "python_source": source.hexdigest(),
                "native_source": native_source,
                "threads": w.threads,
                "inner_reps": w.inner_reps,
            }
        ),
        flush=True,
    )
    outputs = []
    for line in sys.stdin:
        request = json.loads(line)
        if "save" in request:
            np.savez(request["save"], *outputs)
            print("{}", flush=True)
            continue
        start = request["sample"] * w.inner_reps
        args = ring[start : start + w.inner_reps]
        outputs.clear()
        before = counters.snapshot()
        values = [fn(arg) for arg in args]
        elapsed = counters.delta(before, counters.snapshot())
        if native and _autotune._last.get()["engine"] != "native":
            raise RuntimeError("Benchmark did not execute the native engine")
        outputs.extend(_arrays(values))
        result = {
            "ms": elapsed["wall_ms"] / w.inner_reps,
            "cpu_ms": (elapsed["cpu_user_ms"] + elapsed["cpu_sys_ms"]) / w.inner_reps,
            "rss_mb": elapsed["peak_rss_mb"],
            "input": output_digest(*_arrays(args)),
            "output": output_digest(*outputs),
        }
        del values
        print(json.dumps(result, allow_nan=False), flush=True)


def _request(process, **request):
    print(json.dumps(request), file=process.stdin, flush=True)
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"Benchmark worker exited with status {process.wait()}")
    return json.loads(line)


def _check(a, b):
    if a["input"] != b["input"]:
        raise AssertionError("Baseline and candidate received different inputs")
    if a["output"] == b["output"]:
        return
    with np.load(a["path"]) as ref, np.load(b["path"]) as got:
        if ref.files != got.files:
            raise AssertionError("Output count mismatch")
        for key in ref.files:
            x, y = ref[key], got[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise AssertionError("Output shape or dtype mismatch")
            # Scale the absolute floor to this output, especially for tiny noise spectra.
            floor = 2e-14 * np.max(np.abs(x), initial=0.0)
            np.testing.assert_allclose(y, x, rtol=2e-11, atol=floor, equal_nan=False)


def measure(name, baseline, candidate, blocks):
    if blocks < 12:
        raise ValueError("At least 12 paired blocks are required")
    workers, metadata = {}, {}
    samples = {"A": [], "B": []}
    with ExitStack() as stack:
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        for label, root in zip("AB", (baseline, candidate)):
            env = dict(os.environ, PYTHONPATH=str(root / "src"), DIFO_REQUIRE_NATIVE="1")
            start = time.perf_counter()
            process = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-m", "tools.harness.paired", str(root), name, str(blocks), label],
                    cwd=Path(__file__).resolve().parents[2],
                    env=env,
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            workers[label] = process
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"Failed to initialize {label} from {root}, status {process.wait()}")
            metadata[label] = json.loads(line)
            metadata[label]["startup_s"] = time.perf_counter() - start

        for _, label in stats.interleave_schedule(blocks):
            sample = len(samples[label])
            row = _request(workers[label], sample=sample)
            other = "B" if label == "A" else "A"
            if sample < len(samples[other]):
                previous = samples[other][sample]
                if row["output"] != previous["output"]:
                    for side, result in ((label, row), (other, previous)):
                        result["path"] = str(Path(temp) / f"{side}.npz")
                        _request(workers[side], save=result["path"])
                _check(previous, row) if label == "B" else _check(row, previous)
                previous.pop("path", None)
                row.pop("path", None)
            samples[label].append(row)
    times = [[r["ms"] for r in rows] for rows in samples.values()]
    means = [np.reshape(t, (blocks, 2)).mean(axis=1) for t in times]
    return {
        "workers": metadata,
        "samples": samples,
        "median_ms": list(np.median(times, axis=1)),
        **stats.paired_abba_compare(*means),
    }


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
