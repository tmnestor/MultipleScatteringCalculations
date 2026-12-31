"""More angles and a higher frequency in the small inversion, with all multiple scattering in the data.

``measure_inversion_design.py`` compares designs by the linear theory of single scattering. Here four of
them are run through the solver: the inversion of ``measure_interface_inversion.py`` for its moderate body,
by the way that its results recommend, every residual with multiple scattering and the Jacobian of single
scattering.

- ``first``: its ten plane waves at 6 and 10 rad/s;
- ``angles``: fifty waves instead, P and SV at 15, 30 and 45 degrees from the normal, each from eight sides,
  and at normal incidence;
- ``frequency``: the ten waves at 6, 10 and 16 rad/s;
- ``both``: the fifty waves at the three frequencies.

The receivers, the noise (3 % at each frequency), the smoothing and the rule for its weight are unchanged.
The grids are finer, for the wavelength of 1.2 km of S waves at 16 rad/s: 10 x 10 x 8 cells of 0.267 km for
the inversion, with 1701 unknowns at their nodes, and 12 x 12 x 8 cells of 0.2 km for the data. All four
designs use the same grids, so that they differ in nothing else.

Run:  PYTHONPATH=. OMP_NUM_THREADS=1 python -u scripts/measure_inversion_angles_frequencies.py
Writes scripts/measure_inversion_angles_frequencies.json.
"""

import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion
from measure_inversion_design import FIRST_WAVES, MORE_WAVES

from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.interface_gradient import LinearisedScattering, receiver_rows

OUT = Path(__file__).with_suffix(".json")
OMEGAS = (6.0, 10.0, 16.0)
GRID = (10, 8, 0.8 / 3)  # of the inversion: cells across, cells deep, side in km
CORE = np.array(inversion.BODIES["moderate"])
ALPHAS = 10.0 ** np.arange(3.0, -0.51, -0.5)
WAVES = FIRST_WAVES + MORE_WAVES
FIRST = np.arange(len(WAVES)) < len(FIRST_WAVES)
DESIGNS = {
    "first": (FIRST, 2),
    "angles": (~FIRST, 2),
    "frequency": (FIRST, 3),
    "both": (~FIRST, 3),
}


def use(waves: list[tuple[str, float, float]], omegas: tuple[float, ...]) -> None:
    """Set the grid, the waves, the frequencies and the weights of ``measure_interface_inversion`` to
    those here."""
    inversion.COARSE, inversion.WAVES, inversion.OMEGAS, inversion.ALPHAS = GRID, waves, omegas, ALPHAS


def data(couplings: iso.InterfaceCouplings, omega: float) -> NDArray:
    """All the waves' data without noise at one frequency, from the grid of 0.2 km, (waves, receivers,
    3)."""
    use(WAVES, OMEGAS)
    across, deep, side = inversion.FINE
    grid, scale = inversion.grid_of(across, deep), 2 * inversion.H / side
    op = iso.LateralOperator(couplings, omega / scale, p=1, r=1)
    points = scale * inversion.RECEIVERS - np.array([0.0, inversion.H, inversion.H])
    rows = receiver_rows(op, points)
    model = inversion.means_of_the_truth(grid, scale, 1)[:, :, None] * CORE
    waves = inversion.waves_at(op.omega)
    out = [LinearisedScattering(op, model, *w, points, tol=1e-8, rows=rows).data for w in waves]
    return np.array(out) * inversion.phases(omega, side)[:, None, None]


def operator(couplings: iso.InterfaceCouplings, omega: float) -> tuple[iso.LateralOperator, NDArray]:
    """The inversion's coupling at one frequency, and its map to the receivers."""
    scale = 2 * inversion.H / GRID[2]
    op = iso.LateralOperator(couplings, omega / scale, p=1, r=1)
    points = scale * inversion.RECEIVERS - np.array([0.0, inversion.H, inversion.H])
    return op, receiver_rows(op, points)


def main() -> None:
    start = time.perf_counter()

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    couplings = iso.InterfaceCouplings(
        inversion.grid_of(*inversion.FINE[:2]),
        window=isp.Window(0.25),
        radius=8.0,
        depth_radius=4.0,
        split=True,
        workers=8,
    )
    log("set-up")
    inner = inversion.on_grid(couplings, inversion.grid_of(*GRID[:2]))
    with ProcessPoolExecutor(
        4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:  # four fit in 16 GB
        fine = [pool.submit(data, couplings, omega) for omega in OMEGAS]
        coarse = [pool.submit(operator, inner, omega) for omega in OMEGAS]
        clean = [f.result() for f in fine]
        log("data")
        ops, rows = zip(*(f.result() for f in coarse), strict=True)
    log("operators of the inversion's grid")

    record: dict = {"unknowns": None, "designs": {}}
    for name, (waves, count) in DESIGNS.items():
        use([w for w, there in zip(WAVES, waves, strict=True) if there], OMEGAS[:count])
        problem = inversion.Problem(
            list(ops[:count]), list(rows[:count]), [d[waves] for d in clean[:count]], CORE
        )
        at_truth = problem.scatterings(problem.truth)
        reachable = problem.entry(0.0, problem.truth, problem.residual(at_truth))["misfit_over_data"]
        each = [
            float(np.linalg.norm(np.array([w.data for w in at]) - d) / np.linalg.norm(d))
            for at, d in zip(at_truth, problem.clean, strict=True)
        ]
        log(f"{name}: misfit of the truth {reachable:.3f}, error of the grid {np.round(each, 4).tolist()}")
        j0 = problem.jacobian(problem.scatterings(np.zeros_like(problem.truth)))
        problem.solves = 0
        path = inversion.invert(problem, False, j0)
        picked = inversion.chosen(path, reachable)
        for i, e in enumerate(path):
            if i not in picked.values():
                del e["model"]
        record["unknowns"] = 3 * problem.to_cells.shape[1]
        record["cells"] = problem.grid.idx.tolist()
        record["truth"] = np.round(problem.truth, 5).tolist()
        record["designs"][name] = {
            "waves": int(waves.sum()),
            "omegas": OMEGAS[:count],
            "real_data": problem.n_data,
            "misfit_of_the_truth": reachable,
            "grid_error": each,
            "discretisation_over_noise": math.sqrt(max(reachable - 1.0, 0.0)),
            "chosen": picked,
            "path": path,
        }
        OUT.write_text(json.dumps(record) + "\n")
    log("done")


if __name__ == "__main__":
    main()
