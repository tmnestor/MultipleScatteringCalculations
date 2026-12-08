"""Measure: the peak memory of the matrix-free polynomial-voxel solve against the grid, to size a machine.

``measure_two_term_fft.py`` measured the two-term error law with ``graded_voxel.fft.solve_graded_sphere_fft``
on grids of up to 80 cells across (degree 0), 48 (degree 1) and 32 (degree 2), about two million unknowns in
each case, on a machine with 16 GB of memory. Its runs took minutes, so time did not stop them. This script
measures what did: the peak resident memory of the same solve, at each degree and grid, and in which of the
solver's two stages the peak falls.

The body is the thin-shell sphere of ``measure_two_term_fft.py`` (uniform core to 0.75 a, graded shell), at
k_S a = 0.5 by default. Only the solve is run: the exact reference and the Born term of the law are not
needed for a measurement of memory, and the results of ``measure_two_term_fft.py`` are not touched.

Each grid is solved in a process of its own, so that its peak is its own. In that process a thread reads the
process's peak resident memory (``ru_maxrss``, which only rises) every 50 ms during the solve. The solver
reports the duration of its kernel stage (the contrast projection, the blocks, the transformed kernel and
the preconditioner), so the last reading before that time is the peak of the kernel stage, and the final
reading is the peak of the whole solve. Recorded with them: the peak before the solve (the interpreter, the
imports and the body's set-up), the unknowns, the number of matrix-vector products, the two times, and the
size of the one array known in advance, the Krylov basis that GMRES fills, (products + 1) vectors of 16
bytes an unknown, at most restart + 1 of them.

Limits of the measurement. Resident memory counts the pages in physical memory: once the machine starts to
compress or swap, the figure falls short of what the solve needs, so a row whose peak is above three
quarters of the machine's memory is flagged as a lower bound. The fit below uses the unflagged rows only.

For each degree a straight line, peak = a + b n^3, is fitted to the rows by least squares (memory is that of
arrays on the grid, whose points grow as n^3, plus a part that does not grow), and from it the largest n
that fits in each of the memory sizes asked for is given, at nine tenths of that size. The prediction is
given only where the line fits: if any row is off by more than a tenth of its measured peak, the peak is not
a straight line in n^3 over the grids measured and no largest n is stated. (The kernel stage builds the
transformed kernel in batches whose working arrays are held to a budget of 2 GB, so its peak can grow more
slowly than the grid until the stored arrays overtake the working ones.)

Run:  conda run --no-capture-output -n seismic python -u scripts/measure_two_term_fft_memory.py
      ... [--p0=32,48,64,80] [--p1=16,24,32,48] [--p2=16,20,24,32] [--ka=0.5] [--hosts=16,64,128,256]
Resumable: rows already stored for the same degree, grid and k_S a are kept. Writes
scripts/measure_two_term_fft_memory.json beside this file.
"""

import json
import platform
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "measure_two_term_fft_memory.json"
CORE_FRAC = 0.75
TOL = 1e-11
RESTART = 100  # the default of solve_graded_sphere_fft
#: ru_maxrss is in bytes on macOS and in kilobytes on Linux
RSS_UNIT = 1 if sys.platform == "darwin" else 1024
#: a peak above this fraction of the machine's memory is recorded as a lower bound
PRESSURE = 0.75
#: the fraction of a machine's memory the prediction lets the solve use
HEADROOM = 0.9
#: a fit whose worst row is off by more than this fraction of the measured peak gives no prediction
MISFIT = 0.1


def peak_rss() -> int:
    """The process's peak resident memory so far, in bytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_UNIT


def machine_memory() -> int:
    """The machine's physical memory, in bytes."""
    if sys.platform == "darwin":
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("the machine's memory size was not found in /proc/meminfo")


def one(p: int, n: int, ka: float) -> dict:
    """One solve at degree p on the grid of n cells across, measured; run in its own process (``--one``)."""
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    from gate_sphere_cell_average_vs_mie import CONTRAST, REF
    from measure_graded_voxel_resolution import radial
    from pilot_graded_sphere_vs_exact import RADIUS

    from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft

    core = RADIUS * CORE_FRAC
    omega = ka * REF.beta / RADIUS
    k_hat = np.array([1.0, 0.0, 0.0])

    def prof(pos: np.ndarray) -> float:
        return radial("s5", core, float(np.linalg.norm(pos)))

    before = peak_rss()
    samples: list[tuple[float, int]] = []
    stop = threading.Event()
    t0 = time.perf_counter()

    def sample() -> None:
        while not stop.wait(0.05):
            samples.append((time.perf_counter() - t0, peak_rss()))

    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()
    timings: dict[str, float] = {}
    res = solve_graded_sphere_fft(
        omega, RADIUS, REF, CONTRAST, n, prof, k_hat, k_hat, "P", p=p, r=p, gmres_tol=TOL, timings=timings
    )
    stop.set()
    watcher.join()
    peak = peak_rss()
    kernel_peak = max((m for t, m in samples if t <= timings["kernel_s"]), default=before)
    unknowns = int(res.psi.shape[0] * (1 if p == 0 else res.psi.shape[1]) * 9)
    products = int(timings["products"])
    memory = machine_memory()
    return {
        "p": p,
        "n": n,
        "ka_s": ka,
        "cells": int(res.psi.shape[0]),
        "unknowns": unknowns,
        "products": products,
        "kernel_s": timings["kernel_s"],
        "solve_s": timings["solve_s"],
        "peak_before_bytes": before,
        "peak_kernel_stage_bytes": kernel_peak,
        "peak_bytes": peak,
        "krylov_basis_bytes": (min(products, RESTART) + 1) * unknowns * 16,
        "lower_bound": bool(peak > PRESSURE * memory),
        "machine_memory_bytes": memory,
        "machine": platform.machine(),
        "host": platform.node().split(".")[0],
    }


def fit(rows: list[dict]) -> tuple[float, float] | None:
    """The line peak = a + b n^3 through the rows that are not lower bounds; None with fewer than two."""
    good = [r for r in rows if not r["lower_bound"]]
    if len(good) < 2:
        return None
    x = np.array([float(r["n"]) ** 3 for r in good])
    y = np.array([float(r["peak_bytes"]) for r in good])
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def report(rows: list[dict], hosts: list[float]) -> dict:
    """Print the table and the fits; return the fits and the predictions, to be stored."""
    gb = 1e9
    fits: dict = {}
    print(
        "\n  p    n   unknowns  products | before  kernel stage  whole solve (GB) | Krylov basis (GB) | "
        "kernel s, solve s"
    )
    for r in sorted(rows, key=lambda r: (r["p"], r["n"])):
        flag = "  LOWER BOUND: the machine was short of memory" if r["lower_bound"] else ""
        print(
            f"  {r['p']}  {r['n']:3d}  {r['unknowns']:9,d}  {r['products']:7d} | {r['peak_before_bytes'] / gb:6.2f}"
            f"  {r['peak_kernel_stage_bytes'] / gb:12.2f}  {r['peak_bytes'] / gb:11.2f}      | "
            f"{r['krylov_basis_bytes'] / gb:17.2f} | {r['kernel_s']:.0f}, {r['solve_s']:.0f}{flag}"
        )
    print(f"\n  peak = a + b n^3; the largest n within {HEADROOM:g} of a machine's memory:")
    for p in sorted({r["p"] for r in rows}):
        line = fit([r for r in rows if r["p"] == p])
        if line is None:
            print(f"  p = {p}: fewer than two usable rows, no fit")
            continue
        a, b = line
        good = [r for r in rows if r["p"] == p and not r["lower_bound"]]
        misfit = max(abs(a + b * r["n"] ** 3 - r["peak_bytes"]) / r["peak_bytes"] for r in good)
        fits[str(p)] = {
            "a_bytes": a,
            "b_bytes_per_n3": b,
            "worst_misfit": misfit,
            "usable": misfit <= MISFIT,
        }
        head = f"  p = {p}: a = {a / gb:.2f} GB, b = {b / gb * 1e6:.3f} GB per million n^3, worst misfit {misfit:.0%}"
        if misfit > MISFIT:
            print(f"{head};  NOT a straight line in n^3: no prediction")
            continue
        largest = {f"{h:g}": int(((HEADROOM * h * gb - a) / b) ** (1 / 3)) for h in hosts}
        fits[str(p)]["largest_n_for_host_gb"] = largest
        print(f"{head};  " + ", ".join(f"{h} GB: n = {v}" for h, v in largest.items()))
    return fits


def main() -> int:
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    ka = float(opts.get("ka", "0.5"))
    if "one" in opts:
        p, n = (int(v) for v in opts["one"].split(","))
        print("ROW " + json.dumps(one(p, n, ka)), flush=True)
        return 0
    plan = {
        0: opts.get("p0", "32,48,64,80"),
        1: opts.get("p1", "16,24,32,48"),
        2: opts.get("p2", "16,20,24,32"),
    }
    hosts = [float(v) for v in opts.get("hosts", "16,64,128,256").split(",")]
    rows: list[dict] = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    have = {(r["p"], r["n"], r["ka_s"]) for r in rows}
    for p, text in plan.items():
        for n in (int(v) for v in text.split(",") if v):
            if (p, n, ka) in have:
                print(f"p = {p}, n = {n}: already stored", flush=True)
                continue
            print(f"p = {p}, n = {n}: solving ...", flush=True)
            got = subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), f"--one={p},{n}", f"--ka={ka:g}"],
                capture_output=True,
                text=True,
            )
            line = next((s for s in got.stdout.splitlines() if s.startswith("ROW ")), None)
            if got.returncode != 0 or line is None:
                print(f"   failed (exit {got.returncode}):\n{got.stderr[-2000:]}", flush=True)
                continue
            row = json.loads(line[4:])
            rows.append(row)
            print(
                f"   {row['unknowns']:,d} unknowns, peak {row['peak_bytes'] / 1e9:.2f} GB "
                f"({row['kernel_s']:.0f} s + {row['solve_s']:.0f} s)",
                flush=True,
            )
            OUT.write_text(
                json.dumps({"core_frac": CORE_FRAC, "gmres_tol": TOL, "rows": rows}, indent=2) + "\n"
            )
    fits = report(rows, hosts)
    OUT.write_text(
        json.dumps({"core_frac": CORE_FRAC, "gmres_tol": TOL, "rows": rows, "fits": fits}, indent=2) + "\n"
    )
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
