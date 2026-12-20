"""Include the optional ctypes library in platform wheels."""

import os
import platform
import runpy
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def _require_native() -> bool:
    return os.environ.get("DIFO_REQUIRE_NATIVE", "").strip().lower() in {"1", "true", "yes", "on"}


class NativeWheelHook(BuildHookInterface):
    def initialize(self, version, build_data):
        # Editable installs import directly from src instead of the wheel.
        if version != "standard":
            return
        root = Path(self.root)
        native = runpy.run_path(str(root / "scripts" / "build_native.py"))
        package = native["source_package"](root)
        machine = platform.machine().lower()
        deployment = None
        wheel_platform = f"linux_{machine}"
        if sys.platform == "darwin":
            target = sysconfig.get_platform().split("-")[1]
            major, minor, *_ = map(int, (target + ".0").split("."))
            if machine == "arm64":
                major = max(11, major)
            if major >= 11:
                minor = 0  # macOS wheel compatibility tags use major versions from 11 onwards
            deployment = f"{major}.{minor}"
            wheel_platform = f"macosx_{major}_{minor}_{machine}"
        self._temp = tempfile.TemporaryDirectory()
        try:
            binary = native["build"](package, Path(self._temp.name), deployment_target=deployment)
        except (OSError, subprocess.CalledProcessError) as exc:
            reason = getattr(exc, "stderr", None) or str(exc)
            if _require_native():
                raise RuntimeError(f"DIFO_REQUIRE_NATIVE=1: native build failed: {reason}") from exc
            self._warn_fallback(reason)
            return
        if binary is None:
            reason = f"native builds do not support {sys.platform}/{machine}"
            if _require_native():
                raise RuntimeError(f"DIFO_REQUIRE_NATIVE=1: {reason}")
            self._warn_fallback(reason)
            return
        build_data["force_include"][str(binary)] = f"{package.name}/{binary.name}"
        if sys.platform == "darwin" and machine == "arm64" and int(platform.mac_ver()[0].split(".")[0]) >= 15:
            metal = runpy.run_path(str(root / "scripts" / "build_metal.py"))
            bridge = metal["build"](package, Path(self._temp.name), deployment)
            build_data["force_include"][str(bridge)] = f"{package.name}/metal/{bridge.name}"
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{wheel_platform}"

    def _warn_fallback(self, reason):
        self.app.display_warning(
            f"difo: building without the C++ kernel; the core install uses NumPy.\n{reason.strip()}"
        )

    def finalize(self, version, build_data, artifact_path):
        if version == "standard":
            self._temp.cleanup()
