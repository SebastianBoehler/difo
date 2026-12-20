"""Build the separate Metal bridge for editable installs and arm64 wheels."""

import platform
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path


def build(package, directory, deployment_target):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Metal requires an Apple Silicon Mac")
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        raise RuntimeError("Metal requires macOS 15 or newer")
    native = runpy.run_path(str(Path(__file__).with_name("build_native.py")))
    src = package / "_native_src"
    dest = directory / "_metal.dylib"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        output = Path(tmp) / dest.name
        native["_run_compile"](
            [
                *native["_compiler_setup"](sys.platform),
                "-arch",
                "arm64",
                f"-mmacosx-version-min={deployment_target}",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fobjc-arc",
                "-dynamiclib",
                f"-I{src}",
                *native["_definitions"](package, False),
                *(str(p) for p in sorted(src.glob("*.cpp"))),
                *(str(p) for p in sorted((package / "metal").glob("*.mm"))),
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-framework",
                "QuartzCore",
                "-o",
                str(output),
            ]
        )
        output.replace(dest)
    return dest


if __name__ == "__main__":
    package = Path(__file__).resolve().parents[1] / "src/difo"
    try:
        print(build(package, package / "metal", "15.0"))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.stderr or str(exc)) from exc
