from __future__ import annotations

import ctypes
import gc
from typing import Any

import humanize
import psutil

from lib.display import section


def _fmt(n: int) -> str:
    return humanize.naturalsize(n, binary=True)


def _mem_info() -> dict:
    p = psutil.Process()
    mi = p.memory_info()
    vm = psutil.virtual_memory()
    return {
        "rss": mi.rss,
        "system_available": vm.available,
        "system_percent": vm.percent,
    }


def free(*objects: Any) -> None:
    """Delete references to objects, run the garbage collector, and report RSS before/after."""
    before = _mem_info()
    del objects
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    after = _mem_info()

    section(
        "Memory",
        {
            "rss_before": _fmt(before["rss"]),
            "rss_after": _fmt(after["rss"]),
            "rss_freed": _fmt(before["rss"] - after["rss"]),
            "system_available": _fmt(after["system_available"]),
            "system_percent": f"{after['system_percent']}%",
        },
    )
