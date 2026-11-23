#!/usr/bin/env python3
"""Build the optional cold-fused C++ kernel for this host."""

import os
import platform
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    package = Path(__file__).resolve().parents[1] / "src" / "differometor_fast"
    system = sys.platform
    if system == "darwin":
        extension, link = "dylib", ["-dynamiclib"]
    elif system == "linux":
        extension, link = "so", ["-shared"]
    else:
        raise SystemExit(f"The native kernel build does not support {system}")
    target = package / f"_native_kernel-{system}-{platform.machine().lower()}.{extension}"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    with tempfile.TemporaryDirectory(dir=package) as tmp:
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
        )
        output.replace(target)
    print(target)


if __name__ == "__main__":
    main()
