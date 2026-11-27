"""Process memory readings for run logs (RSS now, peak RSS, private bytes)."""

from __future__ import annotations

import psutil

_PROC = psutil.Process()


def memory_mb() -> dict[str, float]:
    """rss: resident now; peak: peak resident (Windows peak working set; Linux/macOS ru_maxrss);
    private: committed private bytes (Windows) or virtual size (elsewhere)."""
    mi = _PROC.memory_info()
    peak = getattr(mi, "peak_wset", None)
    if peak is None:
        import resource
        import sys
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = ru if sys.platform == "darwin" else ru * 1024  # bytes on macOS, KiB on Linux
    private = getattr(mi, "private", mi.vms)
    return {"rss": mi.rss / 2**20, "peak": peak / 2**20, "private": private / 2**20}
