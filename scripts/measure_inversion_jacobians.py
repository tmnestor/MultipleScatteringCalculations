"""Why the Jacobian of single scattering is nearly good enough in the small inversion.

An inversion that keeps the Jacobian J0 at zero contrast, but takes every residual r with multiple
scattering, can settle only where J0^T r + alpha D^T D m = 0. With the exact Jacobian J it is where
J^T r + alpha D^T D m = 0. So the two solutions differ, to first order in the difference, by

    (J^T J + alpha D^T D)^-1 (J - J0)^T r,

the product of two things: how wrong J0 is, and how much of the data is still unexplained. J0 is exact at
the start, where there is no body and the residual is the whole data; it is most wrong at the end, where the
residual is little more than noise.

For each body of ``measure_interface_inversion.py``, at the model that its single-scattering Jacobian
reached at the misfit of the true body, this measures: the residual there over that at the start; the
difference J - J0 over J, as the root of the sum of squares of all entries, each over the noise of its
datum; the shift above over the true body; and what one Gauss-Newton step with the exact Jacobian makes of
that model at the same alpha.

Run:  PYTHONPATH=. OMP_NUM_THREADS=8 python -u scripts/measure_inversion_jacobians.py
Writes scripts/measure_inversion_jacobians.json; reads the data and the models of
``measure_interface_inversion.py``.
"""

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion

from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.interface_gradient import receiver_rows

OUT = Path(__file__).with_suffix(".json")


def shift(j: NDArray, j0: NDArray, residual: NDArray, smooth: NDArray, alpha: float) -> NDArray:
    """How far the solution with J0 lies from that with J, to first order."""
    return np.linalg.solve(j.T @ j + alpha * smooth.T @ smooth, (j - j0).T @ residual)


def compare(problem: inversion.Problem, found: dict) -> dict:
    """The two Jacobians at the model ``found``, and one step with the exact one from there."""
    alpha, cells = found["alpha"], np.array(found["model"])
    m = np.linalg.lstsq(problem.to_cells, cells.reshape(-1, 3), rcond=None)[0]
    assert np.abs(problem.cells(m) - cells).max() < 2e-5  # stored to five decimals
    norm = np.array([1.0, 1 / 3, 1 / 3, 1 / 3])[:, None]  # the mean square of 1 and of xi

    def size(model: NDArray) -> float:
        return float(np.sqrt(np.sum(norm * model**2)))

    nothing = problem.scatterings(np.zeros_like(problem.truth))
    j0, start = problem.jacobian(nothing), problem.residual(nothing)
    waves = problem.scatterings(problem.cells(m))
    residual, j = problem.residual(waves), problem.jacobian(waves)
    moved = problem.step(j, j @ m.ravel() - residual, alpha)
    after = problem.entry(
        alpha, problem.cells(moved), problem.residual(problem.scatterings(problem.cells(moved)))
    )
    before = problem.entry(alpha, problem.cells(m), residual)
    predicted = shift(j, j0, residual, problem.smooth, alpha).reshape(-1, 3)
    return {
        "alpha": alpha,
        "misfit_at_the_start": float(start @ start / problem.n_data),
        "residual_over_that_at_the_start": float(np.linalg.norm(residual) / np.linalg.norm(start)),
        "jacobian_difference": float(np.linalg.norm(j - j0) / np.linalg.norm(j)),
        "shift_over_truth": size(problem.cells(predicted)) / size(problem.truth),
        "step_over_truth": size(problem.cells(moved - m)) / size(problem.truth),
        "before": {k: before[k] for k in ("misfit_over_data", "model_error")},
        "after_one_exact_step": {k: after[k] for k in ("misfit_over_data", "model_error")},
    }


def problems() -> Iterator[tuple[str, inversion.Problem, dict]]:
    """Each body: its name, its data on the grid of the inversion, and what was found for it."""
    couplings = iso.InterfaceCouplings(
        inversion.grid_of(*inversion.COARSE[:2]),
        window=isp.Window(0.25),
        radius=8.0,
        depth_radius=4.0,
        split=True,
        workers=8,
    )
    ops = [inversion.coarse_operator(couplings, omega) for omega in inversion.OMEGAS]
    points = 2 * inversion.H / inversion.COARSE[2] * inversion.RECEIVERS
    points = points - np.array([0.0, inversion.H, inversion.H])
    rows = [receiver_rows(op, points, workers=inversion.WORKERS) for op in ops]
    stored = json.loads(inversion.DATA.read_text())
    if stored["described"] != json.loads(json.dumps(inversion.described())):
        raise SystemExit(f"{inversion.DATA}: made with other settings; run measure_interface_inversion.py.")
    found = json.loads(inversion.OUT.read_text())
    for body, core in inversion.BODIES.items():
        clean = [np.array(d) @ np.array([1.0, 1.0j]) for d in stored["data"][body]]
        yield body, inversion.Problem(ops, rows, clean, np.array(core)), found[body]


def main() -> None:
    start, record = time.perf_counter(), {}
    for body, problem, found in problems():
        way = found["ways"]["born jacobian"]
        record[body] = compare(problem, way["path"][way["chosen"]["discrepancy"]])
        print(f"[{time.perf_counter() - start:5.0f} s] {body}: {json.dumps(record[body])}", flush=True)
        OUT.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
