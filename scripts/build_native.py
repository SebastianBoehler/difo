#!/usr/bin/env python3
"""Build the optional C++ kernel for this host."""

import argparse
import hashlib
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


def source_package(root):
    settings = tomllib.loads((root / "pyproject.toml").read_text())
    return (root / settings["tool"]["hatch"]["version"]["path"]).parent


def source_digest(package):
    """Identify the production sources and headers independently of checkout location."""
    digest = hashlib.sha256()
    for path in sorted((package / "_native_src").iterdir()):
        if path.suffix in {".cpp", ".h"}:
            digest.update(path.name.encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _definitions(package, profile_phases):
    flags = [f'-DDIFO_SOURCE_SHA256="{source_digest(package)}"']
    if profile_phases:
        flags.append("-DDIFO_PROFILE_PHASES")
    return flags


def _compiler_setup(system):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler:
        raise FileNotFoundError("No C++ compiler configured")
    if system == "darwin" and shutil.which(compiler[0]) in {"/usr/bin/c++", "/usr/bin/clang++"}:
        # Calling the system compiler stubs can prompt to install Xcode Command Line Tools.
        subprocess.run(["xcode-select", "--print-path"], check=True, capture_output=True, text=True)
    return compiler


def _run_compile(cmd):
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    return proc


def _sanitizer_flags(sanitize):
    if not sanitize:
        return []
    flags = [f"-fsanitize={sanitize}", "-fno-omit-frame-pointer", "-g", "-O1"]
    return flags


def build(package, directory, *, deployment_target=None, sanitize=None, profile_phases=False):
    system, machine = sys.platform, platform.machine().lower()
    if system == "darwin" and machine in {"arm64", "x86_64"}:
        extension, link = "dylib", ["-dynamiclib", "-arch", machine]
        if deployment_target:
            link.append(f"-mmacosx-version-min={deployment_target}")
    elif system == "linux" and machine in {"aarch64", "x86_64"}:
        extension, link = "so", ["-shared"]
    else:
        return None
    target = directory / f"_native_kernel-{system}-{machine}.{extension}"
    compiler = _compiler_setup(system)
    extra = shlex.split(os.environ.get("CXXFLAGS", ""))
    san_flags = _sanitizer_flags(sanitize)
    opt = [] if san_flags else ["-O3"]
    defs = _definitions(package, profile_phases)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        output = Path(tmp) / target.name
        sources = sorted((package / "_native_src").glob("*.cpp"))
        _run_compile(
            [
                *compiler,
                "-std=c++17",
                *opt,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-Wshadow",
                "-fvisibility=hidden",
                "-fPIC",
                "-ffp-contract=off",
                "-pthread",
                *defs,
                *san_flags,
                *extra,
                *link,
                *(str(p) for p in sources),
                "-o",
                str(output),
            ]
        )
        output.replace(target)
    return target


def test_cpp(package, *, sanitize=None, profile_phases=False):
    system = sys.platform
    compiler = _compiler_setup(system)
    extra = shlex.split(os.environ.get("CXXFLAGS", ""))
    san_flags = _sanitizer_flags(sanitize)
    opt = [] if san_flags else ["-O2"]
    defs = _definitions(package, profile_phases)
    native_src = package / "_native_src"
    sources = [*sorted(native_src.glob("*.cpp")), *sorted((native_src / "tests").glob("*.cpp"))]
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "test_native"
        _run_compile(
            [
                *compiler,
                "-std=c++17",
                *opt,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-Wshadow",
                "-ffp-contract=off",
                "-pthread",
                f"-I{native_src}",
                *defs,
                *san_flags,
                *extra,
                *(str(p) for p in sources),
                "-o",
                str(exe),
            ]
        )
        proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitize", default="", help="comma-separated sanitizers, e.g. asan,ubsan or tsan")
    parser.add_argument("--profile-phases", action="store_true", help="enable DIFO_PROFILE_PHASES timers")
    parser.add_argument("--test-cpp", action="store_true", help="compile and run C++ unit tests")
    args = parser.parse_args()
    san_map = {"asan,ubsan": "address,undefined", "tsan": "thread"}
    sanitize = san_map.get(args.sanitize, args.sanitize)
    package = source_package(Path(__file__).resolve().parents[1])
    try:
        if args.test_cpp:
            test_cpp(package, sanitize=sanitize or None, profile_phases=args.profile_phases)
            return
        target = build(package, package, sanitize=sanitize or None, profile_phases=args.profile_phases)
    except subprocess.CalledProcessError as exc:
        raise SystemExit((exc.stderr or "") + (exc.stdout or "")) from exc
    except OSError as exc:
        raise SystemExit(str(exc)) from exc
    if target is None:
        raise SystemExit(f"The native kernel build does not support {sys.platform}/{platform.machine()}")
    print(target)


if __name__ == "__main__":
    main()
