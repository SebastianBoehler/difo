"""CPU allocation and memory readings without importing JAX or psutil."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from functools import cache, lru_cache
from operator import index
from pathlib import Path
from time import monotonic

_threads = "auto"
_chunk_size = "auto"


def configure(threads, chunk_size):
    global _threads, _chunk_size
    if threads is not None:
        _threads = threads
    if chunk_size is not None:
        _chunk_size = chunk_size


def positive_setting(name, value):
    if value is None or (isinstance(value, str) and value == "auto"):
        return value
    try:
        count = index(value)
    except TypeError:
        count = 0
    if isinstance(value, bool) or not 0 < count < 2**31:
        raise ValueError(f"{name} must be a positive integer or 'auto', got {value!r}")
    return count


def threads():
    if _threads != "auto":
        return _threads
    value = os.environ.get("DIFO_NATIVE_THREADS")
    if value not in (None, "", "auto"):
        return positive_setting("DIFO_NATIVE_THREADS", int(value) if value.isdecimal() else value)
    return cpu().threads


def chunk_size():
    return None if _chunk_size == "auto" else _chunk_size


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def _sysctl(name):
    try:
        return int(subprocess.check_output(["sysctl", "-n", name], stderr=subprocess.DEVNULL, timeout=1))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


@cache
def _groups(controller):
    """Mounted controller directories from this process to the cgroup mount."""
    memberships = {}
    for line in _read("/proc/self/cgroup").splitlines():
        _, names, path = line.split(":", 2)
        memberships.update((name, Path(path)) for name in names.split(","))
    for line in _read("/proc/self/mountinfo").splitlines():
        mount, _, fs = line.partition(" - ")
        kind, _, options = fs.split()
        if kind == "cgroup2":
            name = ""
        elif kind == "cgroup" and controller in options.split(","):
            name = controller
        else:
            continue
        if name not in memberships:
            continue
        root, point = (Path(v.replace(r"\040", " ")) for v in mount.split()[3:5])
        relative = memberships[name]
        if relative.is_relative_to(root):
            relative = relative.relative_to(root)
        else:
            # Cgroup namespaces can report "/" while mountinfo exposes the host root.
            relative = relative.relative_to("/")
        leaf = point / relative
        return kind, (leaf, *(p for p in leaf.parents if p.is_relative_to(point)))
    return "", ()


def _quota():
    kind, paths = _groups("cpu")
    limits = []
    for path in paths:
        if kind == "cgroup2":
            fields = _read(path / "cpu.max").split()
        else:
            fields = [_read(path / name) for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us")]
        if len(fields) == 2 and all(v.isdecimal() and int(v) > 0 for v in fields):
            limits.append(int(fields[0]) / int(fields[1]))
    return min(limits, default=None)


@cache
def _all_cpus():
    return frozenset(range(os.cpu_count() or 1))


def affinity():
    if not hasattr(os, "sched_getaffinity"):
        return _all_cpus()
    try:
        return frozenset(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return frozenset(range(os.cpu_count() or 1))


@cache
def _physical(cpus):
    if sys.platform == "linux":
        siblings = {_read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") for cpu in cpus}
        if "" not in siblings:
            return len(siblings)
    if sys.platform == "darwin":
        return min(len(cpus), _sysctl("hw.physicalcpu") or len(cpus))
    return len(cpus)


@dataclass(frozen=True)
class CPU:
    logical: int
    physical: int
    quota: float | None
    performance: int | None = None

    @property
    def threads(self):
        limits = [self.performance or self.physical]
        if self.quota is not None:
            limits.append(max(1, int(self.quota)))
        for name in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
            value = os.environ.get(name, "").split(",")[0].strip()
            if value.isdecimal() and int(value) > 0:
                limits.append(int(value))
        if "--xla_cpu_multi_thread_eigen=false" in os.environ.get("XLA_FLAGS", ""):
            limits.append(1)
        return min(limits)


@cache
def _cpu(cpus):
    physical = _physical(cpus)
    performance = _sysctl("hw.perflevel0.physicalcpu") if sys.platform == "darwin" else None
    return CPU(len(cpus), physical, _quota(), min(performance, physical) if performance else None)


def cpu():
    return _cpu(affinity())


@cache
def total_ram():
    if sys.platform == "darwin":
        return _sysctl("hw.memsize")
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return None


@lru_cache(maxsize=2)
def _system_available(_interval):
    if sys.platform == "linux":
        for line in _read("/proc/meminfo").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    if sys.platform == "darwin":
        try:
            report = subprocess.check_output(["vm_stat"], text=True, timeout=1)
            page_size = int(report.split("page size of ")[1].split()[0])
            counts = dict(line.rstrip(".").split(":") for line in report.splitlines()[1:] if ":" in line)
            return page_size * sum(int(counts[f"Pages {state}"]) for state in ("free", "inactive", "speculative"))
        except (OSError, subprocess.SubprocessError, IndexError, KeyError, ValueError):
            return None
    return None


def available_ram():
    limits = [v for v in (_system_available(int(monotonic())), total_ram()) if v is not None]
    kind, paths = _groups("memory")
    files = (
        ("memory.max", "memory.current") if kind == "cgroup2" else ("memory.limit_in_bytes", "memory.usage_in_bytes")
    )
    for path in paths:
        maximum, used = (_read(path / name) for name in files)
        if maximum.isdecimal() and used.isdecimal() and int(maximum) < 2**60:
            limits.append(max(0, int(maximum) - int(used)))
    return min(limits, default=None)
