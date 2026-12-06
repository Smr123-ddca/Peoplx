"""
system_service.py
-----------------
Collects lightweight system CPU, RAM, disk, and OS/architecture telemetry
for the Raspberry Pi 3B+ web dashboard.
"""

import os
import platform
import shutil
from pathlib import Path
from typing import Any, Dict, Optional
import config
from src.utils import get_peak_memory_mb


def _read_linux_meminfo() -> Optional[Dict[str, float]]:
    """Fallback memory reader via /proc/meminfo if psutil is unavailable."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        vals: Dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                num = parts[1].strip().split()[0]
                vals[parts[0].strip()] = int(num)
        total_mb = vals.get("MemTotal", 0) / 1024.0
        avail_mb = vals.get("MemAvailable", vals.get("MemFree", 0)) / 1024.0
        used_mb = max(0.0, total_mb - avail_mb)
        pct = round((used_mb / total_mb) * 100.0, 1) if total_mb > 0 else 0.0
        return {
            "total_mb": round(total_mb, 1),
            "used_mb": round(used_mb, 1),
            "available_mb": round(avail_mb, 1),
            "percent": pct,
        }
    except Exception:
        return None


class SystemService:
    """Reports system resource utilization safely without blocking."""

    def __init__(self, storage_root: Path = config.PROJECT_ROOT) -> None:
        self.storage_root = Path(storage_root)

    def get_metrics(self) -> Dict[str, Any]:
        cpu_percent: Optional[float] = None
        ram_info: Optional[Dict[str, float]] = None

        try:
            import psutil

            cpu_percent = round(float(psutil.cpu_percent(interval=None)), 1)
            vm = psutil.virtual_memory()
            ram_info = {
                "total_mb": round(vm.total / (1024.0 * 1024.0), 1),
                "used_mb": round(vm.used / (1024.0 * 1024.0), 1),
                "available_mb": round(vm.available / (1024.0 * 1024.0), 1),
                "percent": round(float(vm.percent), 1),
            }
        except Exception:
            ram_info = _read_linux_meminfo()

        disk_usage = shutil.disk_usage(self.storage_root)
        disk_total_gb = round(disk_usage.total / (1024.0 ** 3), 2)
        disk_free_gb = round(disk_usage.free / (1024.0 ** 3), 2)

        return {
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_cores": os.cpu_count() or 1,
            "cpu_percent": cpu_percent,
            "ram": ram_info,
            "process_peak_ram_mb": get_peak_memory_mb(),
            "disk_total_gb": disk_total_gb,
            "disk_free_gb": disk_free_gb,
        }
