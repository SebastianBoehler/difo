"""Process resource usage and peak RSS for the harness."""

from __future__ import annotations

import resource
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceSnapshot:
    wall_s: float
    utime_s: float
    stime_s: float
    max_rss_bytes: int


def snapshot() -> ResourceSnapshot:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ResourceSnapshot(
        wall_s=time.perf_counter(),
        utime_s=float(ru.ru_utime),
        stime_s=float(ru.ru_stime),
        max_rss_bytes=int(ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024),
    )


def delta(before: ResourceSnapshot, after: ResourceSnapshot) -> dict:
    return {
        "wall_ms": (after.wall_s - before.wall_s) * 1e3,
        "cpu_user_ms": (after.utime_s - before.utime_s) * 1e3,
        "cpu_sys_ms": (after.stime_s - before.stime_s) * 1e3,
        "peak_rss_mb": after.max_rss_bytes / (1024.0 * 1024.0),
    }
