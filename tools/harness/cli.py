"""CLI entrypoint for difo verification and hill-climbing gates."""

from __future__ import annotations

import argparse
import fnmatch
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import accuracy_gate, paired, workloads


def _run_tier1(args) -> int:
    selected = [
        w.name
        for w in workloads.catalog()
        if not args.only or any(fnmatch.fnmatch(w.name, pat) or pat in w.name for pat in args.only)
    ]
    if not selected:
        raise SystemExit(f"No workloads matched --only {args.only}")
    root = Path(args.candidate).resolve()
    if not (root / "src/difo").is_dir():
        raise SystemExit("--candidate must contain src/difo")
    baseline = Path(args.baseline).resolve()
    if baseline == root or not (baseline / "src/difo").is_dir():
        raise SystemExit("--baseline requires a separate built difo checkout")
    results = {}
    for name in selected:
        result = paired.measure(name, baseline, root, args.blocks)
        results[name] = result
        a, b = result["median_ms"]
        print(
            f"{name:34s} {a:.4f} -> {b:.4f} ms  {result['speedup']:.3f}x "
            f"[{1 / result['ci_high']:.3f}, {1 / result['ci_low']:.3f}] {result['verdict']}",
            flush=True,
        )
    if args.record:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "blocks": args.blocks,
            "workloads": results,
        }
        path = Path(args.record)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    verdicts = {r["verdict"] for r in results.values()}
    if "REGRESS" in verdicts:
        return 1
    return 2 if "INCONCLUSIVE" in verdicts or "ACCEPT" not in verdicts else 0


def _run_tier2() -> int:
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, str(root / "scripts" / "build_native.py"), "--sanitize", "asan,ubsan", "--test-cpp"],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(root / "scripts" / "build_native.py"), "--sanitize", "tsan", "--test-cpp"], check=True
    )
    accuracy_gate.verify_native_abi()
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-n", "4"], check=True)
    return 0


def _run_profile() -> int:
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, str(root / "scripts" / "build_native.py"), "--profile-phases"],
        check=True,
    )
    try:
        return _profile_cases()
    finally:
        subprocess.run([sys.executable, str(root / "scripts" / "build_native.py")], check=True)


def _profile_cases() -> int:
    import difo
    from difo import _host, losses, setups

    for name, factory in (("aligo", setups.aligo), ("voyager", setups.voyager)):
        setup, pairs = factory()
        freqs = np.geomspace(20.0, 5000.0, 100)
        arrays, ports, *_ = difo.run_build_step(setup, [("f", "frequency")], freqs, pairs)
        x = np.asarray(difo.initial_parameters(arrays), dtype=complex).real
        arrays.pop("optimized_parameters")
        loss = losses.MeanLogSensitivity(np.asarray(ports).ravel(), noise_detector=-1)
        difo.value_and_grad(loss, x, arrays)
        stats_dict = _host.front(arrays).context._native.last_stats()
        if any(value <= 0 for key, value in stats_dict.items() if key.startswith("phase_")):
            raise RuntimeError(f"Incomplete native profile for {name}: {stats_dict}")
        print(f"=== {name} native phase profile ===")
        print(json.dumps(stats_dict, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="difo verification & performance harness")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tier0", help="fast correctness & ABI gate")
    t1 = sub.add_parser("tier1", help="statistical ABBA/ring benchmark suite")
    t1.add_argument("--blocks", type=int, default=16, help="number of sample blocks (default 16)")
    t1.add_argument("--record", default="", help="write paired measurements as JSON")
    t1.add_argument("--baseline", required=True, help="baseline source tree with native kernel built")
    t1.add_argument("--candidate", default=Path(__file__).resolve().parents[2], help="separate candidate checkout")
    t1.add_argument("--only", nargs="*", default=[], help="filter workload names")
    sub.add_parser("tier2", help="ASan/UBSan/TSan C++ unit tests + full pytest suite")
    sub.add_parser("profile", help="phase-attributed native timing breakdown")
    args = parser.parse_args(argv)

    if args.cmd == "tier0":
        t0 = time.perf_counter()
        res = accuracy_gate.run_tier0()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_accuracy.py",
                "tests/test_wave1_regressions.py",
                "tests/test_fock_density.py",
                "tests/test_open_system.py",
                "tests/test_spatial.py::test_matched_bases_and_centred_selection_rule",
                "-m",
                "not slow",
                "-k",
                "not jax",
            ],
            check=True,
        )
        dt = time.perf_counter() - t0
        print(f"tier0 passed in {dt:.2f}s")
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "tier1":
        return _run_tier1(args)
    if args.cmd == "tier2":
        return _run_tier2()
    if args.cmd == "profile":
        return _run_profile()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
