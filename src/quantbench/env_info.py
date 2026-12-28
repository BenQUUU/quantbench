"""Host hardware and software environment metadata collection."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from typing import Any


def _get_total_ram_gb() -> float | None:
    """Return total physical RAM in GiB using stdlib APIs, or None if unavailable."""
    try:
        if os.name == "nt":

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        else:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / (1024**3), 2)
    except (AttributeError, OSError, ValueError):
        return None
    return None


def _detect_cpu_name() -> str:
    """Return a human-readable CPU name."""
    if os.name != "nt":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        _, _, value = line.partition(":")
                        if value.strip():
                            return value.strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _query_nvidia_gpus() -> list[dict[str, Any]]:
    """Query NVIDIA GPUs via nvidia-smi if present on PATH."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []

    if proc.returncode != 0:
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            mem_mb: int | str = int(parts[2]) if parts[2].isdigit() else parts[2]
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total_mb": mem_mb,
                }
            )
    return gpus


def collect_env_info() -> dict[str, Any]:
    """Collect host OS, CPU, RAM, and GPU metadata."""
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu": _detect_cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": _get_total_ram_gb(),
        "gpus": _query_nvidia_gpus(),
    }
