#!/usr/bin/env python3
"""Build the optional C++ kernel for this host."""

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


def build(package, directory, *, deployment_target=None):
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
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler:
        raise FileNotFoundError("No C++ compiler configured")
    if system == "darwin" and shutil.which(compiler[0]) in {"/usr/bin/c++", "/usr/bin/clang++"}:
        # Calling the system compiler stubs can prompt to install Xcode Command Line Tools.
        subprocess.run(["xcode-select", "--print-path"], check=True, capture_output=True, text=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        output = Path(tmp) / target.name
        sources = sorted((package / "_native_src").glob("*.cpp"))
        subprocess.run(
            [
                *compiler,
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-fPIC",
                "-ffp-contract=off",
                "-pthread",
                *link,
                *(str(p) for p in sources),
                "-o",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        output.replace(target)
    return target


def main():
    package = source_package(Path(__file__).resolve().parents[1])
    try:
        target = build(package, package)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.stderr) from exc
    except OSError as exc:
        raise SystemExit(str(exc)) from exc
    if target is None:
        raise SystemExit(f"The native kernel build does not support {sys.platform}/{platform.machine()}")
    print(target)


if __name__ == "__main__":
    main()
