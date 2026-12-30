#!/usr/bin/env python3
"""Constant cells with the neighbour correction against linear and quadratic cells: error, whole time and memory.

``solve_graded_sphere_fft`` on the graded sphere (core a/2, k_S a = 2, P in, P and SV out at three angles) in four ways:

    constant    p = r = 0
    corrected   p = r = 0 with ``neighbour_correction=True``
    linear      p = r = 1
    quadratic   p = r = 2

each on several grids and at two contrasts. The error is the largest over the six far-field amplitudes, relative to the largest amplitude,
against the exact radial solution. The time is that of the whole call, blocks and kernel included, for one frequency; the fastest of REPEATS
runs, the ways taken in turn, a run longer than LONG seconds not repeated. The grids are those whose 2n - 1 points are themselves a fast
length of the Fourier transform, so that no way pays for padding. Two memories: that of the stored kernel, from its shape; and the peak of
the whole solve, on the larger grids, measured in a process of its own (``--peak``) as the growth of its largest resident size.

``at_equal_error`` interpolates, along each way's own line of log(error), what an error takes. An error that a way did not reach is left out
rather than extrapolated. ``overtaken`` is the error below which quadratic cells cost less than the corrected ones: ``measured`` when the two
lines cross within the errors both reached, ``extrapolated`` when they would cross beyond, from the slope of the last two grids of each.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_corrected_solver_times.py        (about eight minutes; run nothing else meanwhile)
Writes measure_corrected_solver_times.json beside this script.
"""

import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gate_sphere_cell_average_vs_mie import CONTRAST, REF  # noqa: E402
from measure_corrected_constant_cells import X, exact_amplitudes  # noqa: E402
from measure_error_from_fields import FAR, profile  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS  # noqa: E402
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering import MaterialContrast  # noqa: E402
from cubic_scattering.graded_voxel.farfield import graded_far_field  # noqa: E402
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft  # noqa: E402
from cubic_scattering.graded_voxel.solver import GradedVoxelResult  # noqa: E402
from cubic_scattering.sphere_scattering_fft import fast_odd_size  # noqa: E402

KA = 2.0
OMEGA = KA * REF.beta / RADIUS
SCALES = (1.0, 8.0)
GRIDS = {
    "constant": (18, 32),
    "corrected": (8, 11, 14, 18, 25, 32, 41, 53, 63),
    "linear": (5, 8, 11, 14, 18, 25),
    "quadratic": (5, 8, 11, 14, 18),
}
DEGREE = {"constant": 0, "corrected": 0, "linear": 1, "quadratic": 2}
PEAK_FROM = {"corrected": 25, "linear": 11, "quadratic": 8}  # the smallest grid whose peak is measured
REPEATS = 2
LONG = 5.0  # s
ERRORS = (1e-3, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 5e-7)
COSTS = ("seconds", "solve_s", "kernel_MB", "peak_MB")


def kernel_bytes(n: int, degree: int) -> int:
    """The stored kernel: a block of 9 x 9 for each pair of functions and sources, at one point of each orbit of the cube group."""
    half = (fast_odd_size(2 * n - 1) + 1) // 2
    pairs = {0: 1, 1: 4 * 10, 2: 10 * 35}[degree]
    return 16 * 81 * pairs * half * (half + 1) * (half + 2) // 6


def crossing(rows: list[dict], error: float) -> dict | None:
    """What an error takes, by interpolation between the two grids whose errors enclose it."""
    for a, b in zip(rows, rows[1:], strict=False):
        if a["error"] >= error >= b["error"]:
            t = np.log(a["error"] / error) / np.log(a["error"] / b["error"])
            keys = [key for key in ("n", "unknowns", *COSTS) if key in a and key in b]
            return {key: float(a[key] * (b[key] / a[key]) ** t) for key in keys}
    return None


def overtaken(cheap: list[dict], high: list[dict], cost: str) -> dict:
    """The error below which the rows ``high`` cost less than the rows ``cheap``."""
    pair = [[row for row in rows if cost in row] for rows in (high, cheap)]
    top = min(rows[0]["error"] for rows in pair)
    low = max(rows[-1]["error"] for rows in pair)

    def ratio(error: float) -> float:
        costs = [
            np.interp(
                -np.log(error), [-np.log(row["error"]) for row in rows], [np.log(row[cost]) for row in rows]
            )
            for rows in pair
        ]
        return float(np.exp(costs[0] - costs[1]))

    errors = np.geomspace(top, low, 400)
    ratios = np.array([ratio(error) for error in errors])
    out = {"smallest_common_error": low, "ratio_there": float(ratios[-1])}
    if ratios[-1] < 1.0:
        dearer = np.flatnonzero(ratios >= 1.0)
        return {**out, "measured": float(errors[dearer[-1]]) if len(dearer) else float(top)}
    # beyond the grids each cost grows as error^-slope
    slope_high, slope_cheap = (
        float(np.log(rows[-1][cost] / rows[-2][cost]) / np.log(rows[-2]["error"] / rows[-1]["error"]))
        for rows in pair
    )
    if slope_cheap <= slope_high:
        return out
    return {**out, "extrapolated": float(low * ratios[-1] ** (-1.0 / (slope_cheap - slope_high)))}


def solve(way: str, n: int, contrast: MaterialContrast, timings: dict[str, float]) -> GradedVoxelResult:
    return solve_graded_sphere_fft(
        OMEGA, RADIUS, REF, contrast, n, profile, X, X, "P", p=DEGREE[way], r=DEGREE[way],
        gmres_tol=1e-9, timings=timings, neighbour_correction=way == "corrected",
    )  # fmt: skip


def resident_mb() -> float:
    """The largest resident size of this process so far."""
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size / (1e6 if sys.platform == "darwin" else 1e3)


def peak_mb(way: str, n: int) -> float:
    """What one solve adds to the largest resident size of a new process."""
    command = [sys.executable, str(Path(__file__).resolve()), "--peak", way, str(n)]
    return float(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


def amplitudes(res: GradedVoxelResult, dirs: np.ndarray, tangents: np.ndarray) -> np.ndarray:
    """The P and SV far-field amplitudes, as ``exact_amplitudes`` gives them."""
    u = sum(graded_far_field(res, dirs, FAR, X, X, "P")) * 4 * np.pi * REF.rho * FAR
    both = np.stack([np.sum(u * dirs, 1) * REF.alpha**2, np.sum(u * tangents, 1) * REF.beta**2])
    return both * np.exp(-1j * OMEGA * FAR / np.array([REF.alpha, REF.beta]))[:, None]


def measure(scale: float, peaks: dict[tuple[str, int], float]) -> dict[str, list[dict]]:
    """Every way on every grid at one contrast."""
    contrast = MaterialContrast(scale * CONTRAST.Dlambda, scale * CONTRAST.Dmu, scale * CONTRAST.Drho)
    exact, dirs, tangents = exact_amplitudes(KA, scale)
    rows: dict[str, list[dict]] = {way: [{"n": n} for n in ns] for way, ns in GRIDS.items()}
    for _ in range(REPEATS):
        for way, some in rows.items():
            for row in some:
                if row.get("seconds", 0.0) > LONG:
                    continue
                timings: dict[str, float] = {}
                t0 = time.perf_counter()
                res = solve(way, row["n"], contrast, timings)
                seconds = time.perf_counter() - t0
                if seconds < row.get("seconds", np.inf):
                    row.update(seconds=seconds, kernel_s=timings["kernel_s"], solve_s=timings["solve_s"])
                if "error" in row:
                    continue
                row["error"] = float(
                    np.abs(amplitudes(res, dirs, tangents) - exact).max() / np.abs(exact).max()
                )
                row["unknowns"] = len(res.psi) * 9 * (1, 4, 10)[DEGREE[way]]
                row["products"] = int(timings["products"])
                row["kernel_MB"] = kernel_bytes(row["n"], DEGREE[way]) / 1e6
                if (way, row["n"]) in peaks:
                    row["peak_MB"] = peaks[way, row["n"]]
                del res
    return rows


def main() -> int:
    if sys.argv[1:2] == ["--peak"]:
        before = resident_mb()
        solve(sys.argv[2], int(sys.argv[3]), CONTRAST, {})
        print(resident_mb() - before)
        return 0
    peaks = {
        (way, n): peak_mb(way, n) for way, first in PEAK_FROM.items() for n in GRIDS[way] if n >= first
    }
    record: dict = {"machine": machine_record(), "ka_s": KA, "repeats": REPEATS, "contrasts": []}
    for scale in SCALES:
        rows = measure(scale, peaks)
        equal = {f"{e:g}": {way: crossing(some, e) for way, some in rows.items()} for e in ERRORS}
        over = {cost: overtaken(rows["corrected"], rows["quadratic"], cost) for cost in COSTS}
        record["contrasts"].append(
            {"scale": scale, "rows": rows, "at_equal_error": equal, "overtaken": over}
        )
        print(f"contrast x {scale:g}")
        for way, some in rows.items():
            for row in some:
                print(f"  {way:9s} " + ", ".join(f"{key} {value:.4g}" for key, value in row.items()))
        for error, got in equal.items():
            print(f"  error {error}")
            for way, c in got.items():
                if c:
                    print(f"    {way:9s} " + ", ".join(f"{key} {value:.4g}" for key, value in c.items()))
        for cost, found in over.items():
            print(f"  quadratic below corrected in {cost}: {found}", flush=True)
    write_record(__file__, record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
