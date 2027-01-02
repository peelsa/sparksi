# SPDX-License-Identifier: Apache-2.0

"""Low-overhead local controller telemetry for macOS (Apple Silicon / Intel).

Collects real CPU %, GPU %, and unified/system memory % with zero sudo:
- CPU %: Mach ``host_statistics(HOST_CPU_LOAD_INFO)`` tick delta via ctypes.
- Memory % / GiB: ``sysctl -n hw.memsize`` (cached) + ``vm_stat`` active/wired/compressed.
- GPU %: ``ioreg -r -c IOAccelerator -d 1`` ``"Device Utilization %"``.
- Temperature: left omitted (Apple Silicon gates SMC die temps behind root/entitlements).

Returns ``{}`` on non-macOS platforms so Linux controllers are unaffected.
"""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
import threading
from typing import Any

_LOCK = threading.Lock()
_TOTAL_BYTES: int | None = None
_PREV_CPU_TICKS: list[int] | None = None
_HOST_CPU_LOAD_INFO = 3
_HOST_CPU_LOAD_INFO_COUNT = 4
_GPU_UTIL_RE = re.compile(r'"Device Utilization %"=(\d+)')
_PAGE_SIZE_RE = re.compile(r"page size of (\d+) bytes")


def _read_total_bytes() -> int | None:
    global _TOTAL_BYTES
    if _TOTAL_BYTES is not None:
        return _TOTAL_BYTES
    try:
        raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
        value = int(raw)
        if value > 0:
            _TOTAL_BYTES = value
            return value
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def parse_vm_stat(text: str, total_bytes: int) -> dict[str, float]:
    """Parse ``vm_stat`` output into ``mem_pct`` and ``mem_used_gib``."""
    if total_bytes <= 0:
        return {}
    ps_match = _PAGE_SIZE_RE.search(text or "")
    if ps_match is None:
        return {}
    page_size = int(ps_match.group(1))
    if page_size <= 0:
        return {}

    def pages(label: str) -> int:
        hit = re.search(rf"{re.escape(label)}:\s+(\d+)", text)
        return int(hit.group(1)) if hit else 0

    used_pages = (
        pages("Pages active")
        + pages("Pages wired down")
        + pages("Pages occupied by compressor")
    )
    used_bytes = used_pages * page_size
    pct = max(0.0, min(100.0, (used_bytes / total_bytes) * 100.0))
    return {
        "mem_pct": round(pct, 1),
        "mem_used_gib": round(used_bytes / 1024**3, 1),
    }


def parse_gpu_util(text: str) -> float | None:
    """Parse ``ioreg -r -c IOAccelerator -d 1`` for GPU utilization percentage."""
    hit = _GPU_UTIL_RE.search(text or "")
    if hit is None:
        return None
    value = float(hit.group(1))
    return max(0.0, min(100.0, value))


def compute_cpu_pct(prev: list[int] | None, cur: list[int]) -> float | None:
    """Compute CPU busy percentage from two 4-element Mach tick vectors."""
    if prev is None or len(prev) != 4 or len(cur) != 4:
        return None
    deltas = [c - p for p, c in zip(prev, cur)]
    if any(d < 0 for d in deltas):
        return None
    total = sum(deltas)
    if total <= 0:
        return None
    busy = total - deltas[2]  # index 2 is idle
    return round(max(0.0, min(100.0, (busy / total) * 100.0)), 1)


def _read_cpu_ticks() -> list[int] | None:
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        mach_host_self = lib.mach_host_self
        mach_host_self.restype = ctypes.c_uint
        info = (ctypes.c_uint * _HOST_CPU_LOAD_INFO_COUNT)()
        count = ctypes.c_uint(_HOST_CPU_LOAD_INFO_COUNT)
        rc = lib.host_statistics(
            mach_host_self(),
            _HOST_CPU_LOAD_INFO,
            info,
            ctypes.byref(count),
        )
        if rc != 0:
            return None
        return [int(v) for v in info]
    except (OSError, AttributeError, ValueError):
        return None


def sample() -> dict[str, Any]:
    """Return one telemetry sample matching ``history.FIELDS`` on macOS, else ``{}``."""
    global _PREV_CPU_TICKS
    if sys.platform != "darwin":
        return {}
    out: dict[str, Any] = {}
    ticks = _read_cpu_ticks()
    if ticks is not None:
        with _LOCK:
            cpu_pct = compute_cpu_pct(_PREV_CPU_TICKS, ticks)
            _PREV_CPU_TICKS = ticks
        if cpu_pct is not None:
            out["cpu_pct"] = cpu_pct
    total = _read_total_bytes()
    if total is not None:
        try:
            vm = subprocess.check_output(["vm_stat"], text=True, timeout=2)
            out.update(parse_vm_stat(vm, total))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    try:
        io = subprocess.check_output(
            ["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
            text=True,
            timeout=2,
        )
        gpu_pct = parse_gpu_util(io)
        if gpu_pct is not None:
            out["gpu_pct"] = gpu_pct
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return out
