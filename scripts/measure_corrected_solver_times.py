#!/usr/bin/env python3
"""Constant cells with the neighbour correction against linear cells: error, whole time and memory.

``solve_graded_sphere_fft`` on the graded sphere (core a/2, k_S a = 2, P in, P and SV out at three angles) in three ways:

    constant    p = r = 0
    corrected   p = r = 0 with ``neighbour_correction=True``
    linear      p = r = 1

each on several grids and at two contrasts. The error is the largest over the six far-field amplitudes, relative to the largest amplitude,
against the exact radial solution. The time is that of the whole call, blocks and kernel included, for one frequency; the fastest of REPEATS
runs, the ways taken in turn. The memory is that of the stored kernel, the largest array, from its shape.

``at_equal_error`` interpolates, along each way's own line of log(error), the time, the unknowns and the kernel that an error takes. An error
that a way did not reach is left out rather than extrapolated.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_corrected_solver_times.py        (a little over two minutes; run nothing else meanwhile)
Writes measure_corrected_solver_times.json beside this script.
"""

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
from cubic_scattering.sphere_scattering_fft import fast_odd_size  # noqa: E402

KA = 2.0
SCALES = (1.0, 8.0)
GRIDS = {"constant": (16, 32), "corrected": (8, 12, 16, 24, 32, 40), "linear": (6, 8, 12, 16, 24)}
REPEATS = 2
ERRORS = (1e-3, 1e-4, 3e-5, 1e-5)


def kernel_bytes(n: int, degree: int) -> int:
    """The stored kernel: a block of 9 x 9 for each pair of functions and sources, at one point of each orbit of the cube group."""
    half = (fast_odd_size(2 * n - 1) + 1) // 2
    pairs = 1 if degree == 0 else 4 * 10
    return 16 * 81 * pairs * half * (half + 1) * (half + 2) // 6


def crossing(rows: list[dict], error: float) -> dict | None:
    """What an error takes, by interpolation between the two grids whose errors enclose it."""
    for a, b in zip(rows, rows[1:], strict=False):
        if a["error"] >= error >= b["error"]:
            t = np.log(a["error"] / error) / np.log(a["error"] / b["error"])
            return {
                key: float(a[key] * (b[key] / a[key]) ** t)
                for key in ("n", "seconds", "unknowns", "kernel_MB")
            }
    return None


def main() -> int:
    omega = KA * REF.beta / RADIUS
    record: dict = {"machine": machine_record(), "ka_s": KA, "repeats": REPEATS, "contrasts": []}
    for scale in SCALES:
        contrast = MaterialContrast(scale * CONTRAST.Dlambda, scale * CONTRAST.Dmu, scale * CONTRAST.Drho)
        exact, dirs, tangents = exact_amplitudes(KA, scale)
        rows: dict[str, list[dict]] = {way: [{"n": n} for n in ns] for way, ns in GRIDS.items()}
        for _ in range(REPEATS):
            for way, some in rows.items():
                for row in some:
                    degree = 1 if way == "linear" else 0
                    timings: dict[str, float] = {}
                    t0 = time.perf_counter()
                    res = solve_graded_sphere_fft(
                        omega, RADIUS, REF, contrast, row["n"], profile, X, X, "P", p=degree, r=degree,
                        gmres_tol=1e-9, timings=timings, neighbour_correction=way == "corrected",
                    )  # fmt: skip
                    seconds = time.perf_counter() - t0
                    if seconds < row.get("seconds", np.inf):
                        row.update(
                            seconds=seconds, kernel_s=timings["kernel_s"], solve_s=timings["solve_s"]
                        )
                    if "error" in row:
                        continue
                    u = sum(graded_far_field(res, dirs, FAR, X, X, "P")) * 4 * np.pi * REF.rho * FAR
                    both = np.stack(
                        [np.sum(u * dirs, 1) * REF.alpha**2, np.sum(u * tangents, 1) * REF.beta**2]
                    )
                    both = both * np.exp(-1j * omega * FAR / np.array([REF.alpha, REF.beta]))[:, None]
                    row["error"] = float(np.abs(both - exact).max() / np.abs(exact).max())
                    row["unknowns"] = len(res.psi) * 9 * (4 if degree else 1)
                    row["products"] = int(timings["products"])
                    row["kernel_MB"] = kernel_bytes(row["n"], degree) / 1e6
        equal = {f"{e:g}": {way: crossing(some, e) for way, some in rows.items()} for e in ERRORS}
        record["contrasts"].append({"scale": scale, "rows": rows, "at_equal_error": equal})
        print(f"contrast x {scale:g}")
        for way, some in rows.items():
            for row in some:
                print(f"  {way:9s} {row['n']:3d} across: error {row['error']:.2e}, {row['seconds']:6.2f} s (kernel {row['kernel_s']:.2f}, solve "
                      f"{row['solve_s']:.2f}, {row['products']} products), {row['unknowns']} unknowns, kernel {row['kernel_MB']:.0f} MB")  # fmt: skip
        for error, got in equal.items():
            print(f"  error {error}: " + "; ".join(f"{way} {c['seconds']:.2f} s, {c['unknowns']:.0f} unknowns, {c['kernel_MB']:.0f} MB"
                                                   for way, c in got.items() if c), flush=True)  # fmt: skip
    write_record(__file__, record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
