#!/usr/bin/env python3
"""Linear cells with the neighbour correction: the order, and the cost against constant and quadratic cells.

THE IDEA. The leading error of linear cells (p = r = 1) in a smooth body is eq:size1 of the Error paper (app:proof), a sum over the six
quadratic patterns (i, j) that such a cell loses, xi_i^2 - 1/3 (weight w = 1/45) and xi_i xi_j (w = 1/9). With d = d_i d_j, G the static strain
operator of the pattern and chi the wave of the observer with its strain reversed, it is -chi^T M psi, where

    chi^T M psi = sum w h^4 int { dD d(chi psi) + (D d chi + d_i D d_j chi + d_j D d_i chi) d psi + d(D chi) G (dD psi + D d psi) } dV.

The second derivatives are differences of the slopes of neighbouring cells, which are right to second order, so that what is left should be of
sixth order. The contrast F of the scheme is replaced by F + M before the solve, as for constant cells
(``graded_voxel/neighbour_correction.py``, ``LinearNeighbourCorrection``).

THREE TESTS
    sphere      the five cases of ``measure_corrected_constant_cells.py`` against the exact radial solution, without and with the correction;
    irregular   the body of ``measure_irregular_body.py`` with its contrast times 1e-7, against its exact first-order field;
    cost        whole solves at one frequency, k_S a = 2, contrast x 1 and x 8, against corrected constant cells and quadratic cells, all timed
                in the same run, the fastest of two; what an error takes is interpolated as in ``measure_corrected_solver_times.py``.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_corrected_linear_cells.py        (about twelve minutes; run nothing else meanwhile)
Writes measure_corrected_linear_cells.json beside this script.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import measure_neighbour_correction_irregular as irregular  # noqa: E402
from gate_sphere_cell_average_vs_mie import CONTRAST, REF  # noqa: E402
from measure_corrected_constant_cells import X, exact_amplitudes  # noqa: E402
from measure_corrected_solver_times import crossing  # noqa: E402
from measure_error_from_fields import FAR, profile  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS  # noqa: E402
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering import MaterialContrast  # noqa: E402
from cubic_scattering.graded_voxel.farfield import graded_far_field  # noqa: E402
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft  # noqa: E402

CASES = ((2.0, 1.0), (2.0, 8.0), (2.0, 32.0), (2.0, -7.0), (4.0, 8.0))  # k_S a, multiple of the contrast
GRIDS = {"linear": (18, 25), "corrected_linear": (18, 25, 32)}
COST_SCALES = (1.0, 8.0)
COST_GRIDS = {
    "corrected_constant": (14, 18, 25, 32, 41, 53, 63),
    "corrected_linear": (8, 11, 14, 18, 25, 32),
    "quadratic": (8, 11, 14, 18),
}
DEGREE = {"linear": 1, "corrected_linear": 1, "corrected_constant": 0, "quadratic": 2}
IRREGULAR = (12, 16, 24)
ERRORS = (1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 5e-7, 3e-7)
LONG = 5.0  # s: a longer run is not repeated


def run(way: str, n: int, ka: float, scale: float, exact: tuple) -> dict:
    """One solve: its error over the six amplitudes, its time and its products."""
    omega = ka * REF.beta / RADIUS
    contrast = MaterialContrast(scale * CONTRAST.Dlambda, scale * CONTRAST.Dmu, scale * CONTRAST.Drho)
    p, timings = DEGREE[way], {}
    t0 = time.perf_counter()
    res = solve_graded_sphere_fft(
        omega, RADIUS, REF, contrast, n, profile, X, X, "P", p=p, r=p,
        gmres_tol=1e-9, timings=timings, neighbour_correction=way.startswith("corrected"),
    )  # fmt: skip
    seconds = time.perf_counter() - t0
    want, dirs, tangents = exact
    u = sum(graded_far_field(res, dirs, FAR, X, X, "P")) * 4 * np.pi * REF.rho * FAR
    both = np.stack([np.sum(u * dirs, 1) * REF.alpha**2, np.sum(u * tangents, 1) * REF.beta**2])
    both = both * np.exp(-1j * omega * FAR / np.array([REF.alpha, REF.beta]))[:, None]
    return {
        "n": n, "error": float(np.abs(both - want).max() / np.abs(want).max()), "unknowns": len(res.psi) * 9 * (1, 4, 10)[p],
        "products": int(timings["products"]), "seconds": seconds, "solve_s": timings["solve_s"],
    }  # fmt: skip


def with_orders(rows: list[dict]) -> list[dict]:
    for a, b in zip(rows, rows[1:], strict=False):
        b["order"] = float(np.log(a["error"] / b["error"]) / np.log(b["n"] / a["n"]))
    return rows


def show(title: str, rows: list[dict]) -> None:
    text = [
        f"{r['n']}: {r['error']:.2e} ({r.get('order', 0):.2f}, {r['products']}, {r.get('seconds', 0):.1f} s)"
        for r in rows
    ]
    print(f"  {title:19s} " + "; ".join(text), flush=True)


def cost(scale: float) -> dict:
    exact = exact_amplitudes(2.0, scale)
    rows: dict[str, list[dict]] = {way: [] for way in COST_GRIDS}
    for repeat in range(2):
        for way, grids in COST_GRIDS.items():
            for i, n in enumerate(grids):
                if repeat == 0:
                    rows[way].append(run(way, n, 2.0, scale, exact))
                elif rows[way][i]["seconds"] <= LONG:
                    again = run(way, n, 2.0, scale, exact)
                    if again["seconds"] < rows[way][i]["seconds"]:
                        rows[way][i].update(seconds=again["seconds"], solve_s=again["solve_s"])
    equal = {f"{e:g}": {way: crossing(some, e) for way, some in rows.items()} for e in ERRORS}
    for way, some in rows.items():
        show(way, with_orders(some))
    for error, got in equal.items():
        print(
            f"    error {error}: "
            + ", ".join(f"{way} {c['seconds']:.2f} s" for way, c in got.items() if c),
            flush=True,
        )
    return {"scale": scale, "rows": rows, "at_equal_error": equal}


def main() -> int:
    t0 = time.perf_counter()
    record: dict = {"machine": machine_record(), "sphere": [], "irregular_weak": [], "cost": []}
    for ka in (1.0, 3.0):
        omega = ka * irregular.PAPER_REF.beta / irregular.A
        lobes = irregular.weakened(irregular.FIRST, irregular.WEAK)
        want = irregular.born(irregular.PAPER_REF, lobes, omega, irregular.DIRECTIONS)
        rows = []
        for n in IRREGULAR:
            timings: dict[str, float] = {}
            got = irregular.solve(lobes, omega, n, 1, True, timings)
            error = irregular.relative(irregular.amplitudes(got, irregular.DIRECTIONS), want)
            rows.append({"n": n, "error": error, "products": int(timings["products"])})
        print(f"irregular, weak, k_S a = {ka:g}")
        show("corrected_linear", with_orders(rows))
        record["irregular_weak"].append({"k_S_a": ka, "corrected_linear": rows})
    for ka, scale in CASES:
        print(f"sphere, k_S a = {ka:g}, contrast x {scale:g}")
        exact = exact_amplitudes(ka, scale)
        ways = {
            way: with_orders([run(way, n, ka, scale, exact) for n in grids]) for way, grids in GRIDS.items()
        }
        for way, rows in ways.items():
            show(way, rows)
        record["sphere"].append({"ka_s": ka, "scale": scale, **ways})
    for scale in COST_SCALES:
        print(f"cost, contrast x {scale:g}")
        record["cost"].append(cost(scale))
    write_record(__file__, record)
    print(f"{time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
