#!/usr/bin/env python3
"""The neighbour correction of constant cells on a body that is not a sphere.

THE BODY is the first version of ``measure_irregular_body.py``: three overlapping ellipsoidal lobes, tilted and of different sizes, one of
them softer than the background. Its contrasts in lambda, mu and rho vary in different ways through the body, so that the contrast is not one
profile times a constant operator as on the sphere, and they fall to zero with two continuous derivatives. An incident P wave,
20 degrees from the vertical; the P and S far-field amplitudes in nine directions, in norm.

TWO REFERENCES, for the body has no exact solution:

    full    the same body in quadratic cells, REFERENCE across. ``reference_error`` estimates its error from the grid of CHECK across, by
            extrapolation at sixth order;
    weak    the contrast times WEAK, against the exact first-order field, whose lobes have a one-dimensional radial integral each. It
            shares nothing with the cells, and tests the parts of the correction that are of first order in the contrast.

CASES are (k_S a, the number that multiplies the contrast). Errors below a few times ``reference_error`` say nothing.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_neighbour_correction_irregular.py        (about six minutes)
Writes measure_neighbour_correction_irregular.json beside this script.
"""

import sys
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from measure_irregular_body import (  # noqa: E402
    DIRECTIONS,
    FIRST,
    INCIDENT,
    PAPER_REF,
    A,
    Lobe,
    amplitudes,
    batch,
    born,
    material,
    relative,
    weakened,
)
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft  # noqa: E402
from cubic_scattering.graded_voxel.site import cell_contrast_coefficients_all  # noqa: E402
from cubic_scattering.graded_voxel.solver import GradedVoxelResult  # noqa: E402

CASES = ((1.0, 1.0), (3.0, 1.0), (3.0, 4.0))
WEAK = 1e-7
REFERENCE, CHECK = 18, 14
GRIDS = {"constant": (12, 16, 24, 32), "corrected": (12, 16, 24, 32, 41, 53), "linear": (12, 16, 24)}


def solve(
    lobes: tuple[Lobe, ...],
    omega: float,
    n: int,
    p: int,
    corrected: bool = False,
    timings: dict | None = None,
) -> GradedVoxelResult:
    """The cell model of n cells across 2a, of degree p in field and contrast."""

    def delta(centres: NDArray, h: float) -> NDArray:
        each = [
            cell_contrast_coefficients_all(
                batch(b), centres, h, material(b, PAPER_REF), PAPER_REF, omega, degree=p
            )
            for b in lobes
        ]
        return np.sum(each, axis=0)

    # the profile and contrast arguments are not used when cell_delta is given
    return solve_graded_sphere_fft(
        omega, A, PAPER_REF, material(lobes[0], PAPER_REF), n, batch(lobes[0]), INCIDENT, INCIDENT, "P",
        p=p, r=p, gmres_tol=1e-10, cell_delta=delta, neighbour_correction=corrected, timings=timings,
    )  # fmt: skip


def errors(
    lobes: tuple[Lobe, ...], omega: float, want: NDArray, ways: tuple[str, ...]
) -> dict[str, list[dict]]:
    """Every way on its grids, against ``want``; the order is that from the grid before."""
    out: dict[str, list[dict]] = {}
    for way in ways:
        rows: list[dict] = []
        for n in GRIDS[way]:
            timings: dict[str, float] = {}
            got = solve(lobes, omega, n, int(way == "linear"), way == "corrected", timings)
            row = {
                "n": n,
                "error": relative(amplitudes(got, DIRECTIONS), want),
                "products": int(timings["products"]),
            }
            if rows:
                row["order"] = float(np.log(rows[-1]["error"] / row["error"]) / np.log(n / rows[-1]["n"]))
            rows.append(row)
        out[way] = rows
        print(f"    {way:9s} " + "; ".join(f"{r['n']}: {r['error']:.2e} ({r.get('order', 0):.2f}, {r['products']})" for r in rows), flush=True)  # fmt: skip
    return out


def main() -> int:
    t0 = time.perf_counter()
    record: dict = {
        "machine": machine_record(),
        "weak_factor": WEAK,
        "reference": [2, REFERENCE],
        "check": [2, CHECK],
    }
    record["full"], record["weak"] = [], []
    for ka in sorted({ka for ka, _ in CASES}):
        omega = ka * PAPER_REF.beta / A
        lobes = weakened(FIRST, WEAK)
        print(f"weak, k_S a = {ka}", flush=True)
        ways = errors(lobes, omega, born(PAPER_REF, lobes, omega, DIRECTIONS), ("constant", "corrected"))
        record["weak"].append({"k_S_a": ka, **ways})
    for ka, multiple in CASES:
        omega = ka * PAPER_REF.beta / A
        lobes = weakened(FIRST, multiple)
        want = amplitudes(solve(lobes, omega, REFERENCE, 2), DIRECTIONS)
        apart = relative(amplitudes(solve(lobes, omega, CHECK, 2), DIRECTIONS), want)
        row = {
            "k_S_a": ka,
            "multiple": multiple,
            "nonlinear": relative(born(PAPER_REF, lobes, omega, DIRECTIONS), want),
            "check_apart": apart,
            "reference_error": apart / ((REFERENCE / CHECK) ** 6 - 1.0),
        }
        print(f"full, k_S a = {ka}, contrast x {multiple}: first order is off by {row['nonlinear']:.2f}, "
              f"reference error about {row['reference_error']:.1e}", flush=True)  # fmt: skip
        record["full"].append({**row, **errors(lobes, omega, want, ("constant", "corrected", "linear"))})
    write_record(__file__, record)
    print(f"{time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
