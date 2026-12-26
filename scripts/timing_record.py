"""What a stored timing needs beside it: the machine, the threads and the library versions.

Used by the scripts whose costs the papers quote, each of which writes a JSON of its own name beside itself.
"""

import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import threadpoolctl


def processor() -> str:
    """The processor's name, as the operating system gives it."""
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        return out.stdout.strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def machine_record() -> dict:
    """The conditions a timing was taken under (no host name)."""
    blas = [p for p in threadpoolctl.threadpool_info() if p["user_api"] == "blas"]
    return {
        "date": datetime.date.today().isoformat(),
        "processor": processor(),
        "cores": os.cpu_count(),
        "blas": blas[0]["internal_api"] if blas else None,
        "blas_threads": blas[0]["num_threads"] if blas else None,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def write_record(script: str, record: dict) -> Path:
    """Write ``record`` to the JSON of the same name beside ``script``."""
    path = Path(script).resolve().with_suffix(".json")
    path.write_text(json.dumps({"script": Path(script).name, **record}, indent=2) + "\n")
    return path
