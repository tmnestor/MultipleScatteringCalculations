"""A small inversion: the ellipsoid across the interface recovered from its scattered field, with and
without
multiple scattering.

THE TRUTH is the smooth ellipsoid of the Interface paper's comparison with an independent code: half-axes
1.2, 1.2 and 0.8 km, centred on the interface. Three contrasts at its core: ``moderate``, that of the
comparison, 8 GPa in lambda and mu and 0.3 g/cm3 in rho; ``strong``, 24 GPa and 0.6 g/cm3, which gives P
velocities of 6.6 and 7.5 km/s on the two sides, S velocities of 3.9 and 4.2 and densities of 3.1 and 3.4,
those of dense mafic and ultramafic rocks; and ``slow``, -12 GPa and -0.3 g/cm3, which gives 3.5 and 5.7
km/s, 2.2 and 3.1 km/s, and 2.2 and 2.5 g/cm3, those of shales and porous sandstones above and of sound
sediments below. A slower body has S waves too short for the inversion's cells. A step of the inversion that
would leave no solid (mu, the bulk modulus or rho not positive somewhere) is halved.

THE DATA are the scattered displacement at 32 receivers, a square of 4 x 4 at 1.8 km on each side of the
interface, for ten plane waves out of medium A (P at 25 and SV at 20 degrees from the normal, each from four
sides and at normal incidence) and two frequencies. They are computed on 12 x 12 x 8 cells of 0.2 km whose
contrast varies within the cell. Complex Gaussian noise of 3 % of the root mean square of each frequency's
data is added.

THE INVERSION has 8 x 8 x 6 cells of 0.4 km, a box of 3.2 x 3.2 x 2.4 km. Its unknowns are the changes of
lambda, mu and rho at the 7 x 7 x 5 inner nodes of the cells, joined linearly and zero on the box: 735
numbers. Each cell takes the projection of that field on 1, xi_z, xi_x and xi_y. (Changes uniform in each
cell are too coarse on this grid: they miss the data by several times the noise even for the truth; the
record holds the number.) The inversion knows the two half-spaces and starts from nothing. It minimises

    sum ((data - observed) / noise)^2  +  alpha sum (D m)^2,

the first sum over real and imaginary parts, each over the standard deviation of its noise, m the changes
over those at the core, D the differences between neighbouring nodes. The weight alpha is lowered by factors
of sqrt(10) from a large value, each solution the start of the next, until the misfit falls to the noise; at
each weight it steps until the objective falls by less than a thousandth, or eight times. Three ways,
with the same data,
weights and D:

- ``full``: Gauss-Newton with the exact Jacobian (one transposed solve for each receiver and component);
- ``born jacobian``: every residual with multiple scattering, but the Jacobian of single scattering, which
  never changes;
- ``born``: single scattering throughout, a linear problem.

WHAT IS COMPARED. The misfit over the number of data, and the error of the model: the root mean square of
its difference from the truth over that of the truth, each as linear functions in the cells. The noise alone
gives a misfit of one; the error of the inversion's own grid adds to it, and the truth reaches 1.2 to 1.4.
Two choices of alpha: the largest whose misfit falls to that of the truth (the discrepancy principle; the
truth is known here, and in practice the grid's error would be estimated on a trial model), and the one of
least model error, which shows each way at its best.

Run:  PYTHONPATH=. OMP_NUM_THREADS=1 python -u scripts/measure_interface_inversion.py [moderate] [strong]
Writes scripts/measure_interface_inversion_data.json (the data without noise, read again if there) and
measure_interface_inversion.json, from which scripts/plot_interface_inversion.py draws.
"""

import copy
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel.site import BatchProfile, _projection_all
from cubic_scattering.interface_gradient import LinearisedScattering, jacobian, receiver_rows

OUT = Path(__file__).with_suffix(".json")
DATA = OUT.with_name("measure_interface_inversion_data.json")
A, B, H = ReferenceMedium(5.0, 3.0, 2.5), ReferenceMedium(6.5, 3.6, 2.8), 0.05
BODIES = {  # the changes at the core: GPa, GPa, g/cm3
    "moderate": (8.0, 8.0, 0.3),
    "strong": (24.0, 24.0, 0.6),
    "slow": (-12.0, -12.0, -0.3),
}
HALF_AXES = np.array([0.8, 1.2, 1.2])  # z, x, y, km
OMEGAS = (6.0, 10.0)  # rad/s
NOISE = 0.03
FINE = (12, 8, 0.2)  # cells across, cells deep, side in km
COARSE = (8, 6, 0.4)
ALPHAS = 10.0 ** np.arange(3.0, -2.01, -0.5)
STEPS = 8  # Gauss-Newton steps at each alpha, at most
GAIN = 1e-3  # and until the objective falls by less than this fraction
WORKERS = 6
SIDE = np.array([-1.8, -0.6, 0.6, 1.8])
RECEIVERS = np.array([(z, x, y) for z in (-1.8, 1.8) for x in SIDE for y in SIDE])
WAVES = [
    (wave, angle, azimuth)
    for wave, angle in (("P", 25.0), ("SV", 20.0))
    for angle, azimuth in ((angle, 0.0), (angle, 90.0), (angle, 180.0), (angle, 270.0), (0.0, 0.0))
]


def grid_of(across: int, deep: int) -> iso.InterfaceGrid:
    m, k = np.arange(-across // 2, across // 2), np.arange(-deep // 2, deep // 2)
    return iso.InterfaceGrid(np.stack(np.meshgrid(k, m, m, indexing="ij"), -1).reshape(-1, 3), H, A, B)


def on_grid(c: iso.InterfaceCouplings, grid: iso.InterfaceGrid) -> iso.InterfaceCouplings:
    """The set-up of a larger box for a smaller one: the same cells and media, fewer classes."""
    small = copy.copy(c)
    small.grid = grid
    layers, far = set(grid.units[:, 0].tolist()), 2 * int(np.ptp(grid.idx[:, 1]))
    small.classes = {
        k: v for k, v in c.classes.items() if k[0] in layers and k[1] in layers and max(k[2:]) <= far
    }
    return small


def means_of_the_truth(grid: iso.InterfaceGrid, scale: float, degree: int) -> NDArray:
    """The coefficients in each cell of the fraction of the core's contrast, (N, 1 or 4)."""

    def profile(x: NDArray) -> NDArray:
        r = np.linalg.norm((x - np.array([0.0, -H, -H])) / (scale * HALF_AXES), axis=1)
        s = np.clip(2.0 * (1.0 - r), 0.0, 1.0)
        return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)

    coeff = _projection_all(
        BatchProfile(profile), grid.centres, H, MaterialContrast(1.0, 1.0, 1.0), A, degree
    )
    return coeff[:, : 1 if degree == 0 else 4]


def waves_at(omega: float) -> list[tuple[float, float, str]]:
    out = []
    for wave, angle, azimuth in WAVES:
        q = omega * math.sin(math.radians(angle)) / (A.alpha if wave == "P" else A.beta)
        out.append((q * math.cos(math.radians(azimuth)), q * math.sin(math.radians(azimuth)), wave))
    return out


def phases(omega: float, side: float) -> NDArray:
    """What turns each wave's data on a grid of these cells into data of a wave of phase zero at the
    centre of the body.

    A grid of an even number of cells has its centre half a cell from the origin of the solver's incident
    wave, so that data of two grids differ by a phase unless both are referred to the body."""
    return np.array([np.exp(0.5j * side * (kx + ky)) for kx, ky, _ in waves_at(omega)])


def nodes_to_cells(across: int, deep: int) -> NDArray:
    """T: from values at the inner nodes, joined linearly and zero on the box, to each cell's coefficients
    on 1, xi_z, xi_x, xi_y; (4 N, nodes), nodes and cells with z slowest and y fastest.

    The coefficients are the projection of the trilinear field: the mean of the eight corners, and half the
    difference of the means of opposite faces."""
    inner = (deep - 1, across - 1, across - 1)
    number = np.full((deep + 1, across + 1, across + 1), -1)
    number[1:-1, 1:-1, 1:-1] = np.arange(math.prod(inner)).reshape(inner)
    out = np.zeros((deep * across * across, 4, math.prod(inner)))
    for n, cell in enumerate(np.ndindex(deep, across, across)):
        for corner in np.ndindex(2, 2, 2):
            k = number[tuple(np.add(cell, corner))]
            if k >= 0:
                out[n, 0, k] += 1 / 8
                out[n, 1:, k] += (2 * np.array(corner) - 1) / 8
    return out.reshape(-1, math.prod(inner))


def differences(across: int, deep: int) -> NDArray:
    """D: every pair of neighbouring nodes, those on the box being zero; (pairs, nodes)."""
    inner = (deep - 1, across - 1, across - 1)
    number = np.full((deep + 1, across + 1, across + 1), -1)
    number[1:-1, 1:-1, 1:-1] = np.arange(math.prod(inner)).reshape(inner)
    rows = []
    for axis in range(3):
        a = np.moveaxis(number, axis, 0)
        for i, j in zip(a[:-1].ravel(), a[1:].ravel(), strict=True):
            if i >= 0 or j >= 0:
                row = np.zeros(math.prod(inner))
                if i >= 0:
                    row[i] = -1.0
                if j >= 0:
                    row[j] = 1.0
                rows.append(row)
    return np.array(rows)


class Problem:
    """The coarse grid's operators at every frequency, the observed data and the smoothing."""

    def __init__(
        self, ops: list[iso.LateralOperator], rows: list[NDArray], clean: list[NDArray], core: NDArray
    ) -> None:
        self.core = core
        across, deep, side = COARSE
        self.grid = grid_of(across, deep)
        scale = 2 * H / side
        self.truth = means_of_the_truth(self.grid, scale, 1)[:, :, None] * np.ones(3)  # over the core's
        self.to_cells = nodes_to_cells(across, deep)
        self.shift = np.array([0.0, H, H])
        self.ops = ops
        self.rows = rows
        # to the origin of this grid's incident waves
        self.clean = [
            d * phases(omega, side).conj()[:, None, None] for d, omega in zip(clean, OMEGAS, strict=True)
        ]
        rng = np.random.default_rng(20261231)
        self.sigma = [NOISE * float(np.sqrt(np.mean(np.abs(d) ** 2))) for d in self.clean]
        self.observed = [
            d + s * (rng.normal(size=d.shape) + 1j * rng.normal(size=d.shape)) / math.sqrt(2)
            for d, s in zip(self.clean, self.sigma, strict=True)
        ]
        self.n_data = 2 * sum(d.size for d in clean)  # real and imaginary parts
        self.smooth = np.kron(differences(across, deep), np.eye(3))
        self.solves = 0

    def cells(self, m: NDArray) -> NDArray:
        """The cells' coefficients, (N, 4, 3), of the values m at the nodes, (nodes, 3)."""
        return (self.to_cells @ m).reshape(self.truth.shape)

    def least_stiffness(self, model: NDArray) -> float:
        """The least of mu, of the bulk modulus and of rho over all corners of the cells, each over its
        value in the
        half-space there; a real solid has all three positive."""
        above = self.grid.idx[:, 0] < 0
        rho = np.where(above, A.rho, B.rho)
        mu = rho * np.where(above, A.beta, B.beta) ** 2
        lam = rho * np.where(above, A.alpha, B.alpha) ** 2 - 2 * mu
        signs = np.array([[1, z, x, y] for z in (-1, 1) for x in (-1, 1) for y in (-1, 1)])
        d_lam, d_mu, d_rho = np.moveaxis(np.einsum("ca,nal->ncl", signs, model * self.core), -1, 0)
        bulk = lam + 2 * mu / 3
        ratios = (d_mu / mu[:, None], (d_lam + 2 * d_mu / 3) / bulk[:, None], d_rho / rho[:, None])
        return 1 + min(float(x.min()) for x in ratios)

    def scatterings(self, model: NDArray) -> list[list[LinearisedScattering]]:
        """Every wave at every frequency for the cells' coefficients, (N, 4, 3), over the core's."""
        self.solves += len(OMEGAS) * len(WAVES)
        points = 2 * H / COARSE[2] * RECEIVERS - self.shift
        jobs = [
            (op, rows, w) for op, rows in zip(self.ops, self.rows, strict=True) for w in waves_at(op.omega)
        ]
        with ThreadPoolExecutor(WORKERS) as pool:
            got = list(
                pool.map(
                    lambda a: LinearisedScattering(
                        a[0], model * self.core, *a[2], points, tol=1e-6, rows=a[1]
                    ),
                    jobs,
                )
            )
        return [got[i : i + len(WAVES)] for i in range(0, len(got), len(WAVES))]

    def weigh(self, data: list[NDArray]) -> NDArray:
        """The real, then the imaginary parts, each over the standard deviation of its noise; also for the
        rows of a Jacobian."""
        parts = [
            np.concatenate([d.real, d.imag]) * math.sqrt(2) / s
            for d, s in zip(data, self.sigma, strict=True)
        ]
        return np.concatenate(parts)

    def residual(self, waves: list[list[LinearisedScattering]]) -> NDArray:
        return self.weigh(
            [
                np.array([w.data for w in at]).ravel() - o.ravel()
                for at, o in zip(waves, self.observed, strict=True)
            ]
        )

    def jacobian(self, waves: list[list[LinearisedScattering]]) -> NDArray:
        self.solves += len(OMEGAS) * 3 * len(RECEIVERS)
        out = []
        for at in waves:
            j = jacobian(at, WORKERS) * self.core
            j = np.tensordot(j.reshape(-1, len(self.to_cells), 3), self.to_cells, axes=([1], [0]))
            out.append(np.swapaxes(j, 1, 2).reshape(len(j), -1))
        return self.weigh(out)

    def entry(self, alpha: float, model: NDArray, residual: NDArray) -> dict:
        """What is stored of one solution, given by its cells' coefficients."""
        norm = np.array([1.0, 1 / 3, 1 / 3, 1 / 3])  # the mean square of 1 and of xi
        error = [math.sqrt(np.sum(norm * (model - self.truth)[..., i] ** 2)) for i in range(3)]
        size = [math.sqrt(np.sum(norm * self.truth[..., i] ** 2)) for i in range(3)]
        return {
            "alpha": float(alpha),
            "misfit_over_data": float(residual @ residual / self.n_data),
            "model_error": math.hypot(*error) / math.hypot(*size),
            "model_error_by_parameter": [e / s for e, s in zip(error, size, strict=True)],
            "model": np.round(model, 5).tolist(),
        }

    def step(self, j: NDArray, target: NDArray, alpha: float) -> NDArray:
        """The m that minimises |J m - target|^2 + alpha |D m|^2."""
        normal = j.T @ j + alpha * self.smooth.T @ self.smooth
        return np.linalg.solve(normal, j.T @ target).reshape(-1, 3)


def invert(problem: Problem, full: bool, j0: NDArray) -> list[dict]:
    """Gauss-Newton from nothing, with the exact Jacobian or with that of single scattering, along
    ALPHAS."""
    m = np.zeros((problem.to_cells.shape[1], 3))
    out = []
    waves = problem.scatterings(problem.cells(m))
    residual = problem.residual(waves)

    def objective(m: NDArray, residual: NDArray, alpha: float) -> float:
        rough = problem.smooth @ m.ravel()
        return float(residual @ residual + alpha * rough @ rough)

    for alpha in ALPHAS:
        steps = 0
        while steps < STEPS:
            steps += 1
            j = problem.jacobian(waves) if full else j0
            # J (m + dm) = J m - residual, solved for the whole model, so that the smoothing acts on it and
            # not on the step
            wanted = problem.step(j, j @ m.ravel() - residual, alpha)
            now, length = objective(m, residual, alpha), 1.0
            while length > 0.1:
                trial = m + length * (wanted - m)
                if problem.least_stiffness(problem.cells(trial)) <= 0:  # no solid
                    length /= 2
                    continue
                waves_t = problem.scatterings(problem.cells(trial))
                residual_t = problem.residual(waves_t)
                if objective(trial, residual_t, alpha) <= now * (1 + 1e-9):
                    break
                length /= 2
            else:
                break  # no descent along this direction: the best this Jacobian can do at this alpha
            gain = 1 - objective(trial, residual_t, alpha) / now
            m, waves, residual = trial, waves_t, residual_t
            if gain < GAIN:
                break
        out.append(problem.entry(alpha, problem.cells(m), residual))
        out[-1] |= {"steps": steps, "solves_so_far": problem.solves}
        out[-1]["least_stiffness"] = problem.least_stiffness(problem.cells(m))
        print(
            f"  alpha {alpha:8.3g}  misfit {out[-1]['misfit_over_data']:9.4f}  "
            f"model error {out[-1]['model_error']:.4f}  steps {steps}  solves {problem.solves}  "
            f"least stiffness {out[-1]['least_stiffness']:.3f}",
            flush=True,
        )
        if out[-1]["misfit_over_data"] <= 1.0:
            break  # fitted to the noise
    return out


def chosen(path: list[dict], reachable: float) -> dict:
    """The two choices of alpha; ``reachable`` is the misfit of the truth."""
    fits = [i for i, e in enumerate(path) if e["misfit_over_data"] <= reachable]
    best = int(np.argmin([e["model_error"] for e in path]))
    return {"discrepancy": fits[0] if fits else None, "least_model_error": best}


def true_data(couplings: iso.InterfaceCouplings, omega: float) -> dict[str, NDArray]:
    """Each body's data without noise at one frequency, from the fine grid: (waves, receivers, 3); the waves
    have phase zero at the centre of the body."""
    across, deep, side = FINE
    grid, scale = grid_of(across, deep), 2 * H / side
    op = iso.LateralOperator(on_grid(couplings, grid), omega / scale, p=1, r=1)
    points = scale * RECEIVERS - np.array([0.0, H, H])
    rows = receiver_rows(op, points)
    profile = means_of_the_truth(grid, scale, 1)[:, :, None]
    out = {}
    for body, core in BODIES.items():
        model = profile * np.array(core)
        waves = [
            LinearisedScattering(op, model, *w, points, tol=1e-8, rows=rows) for w in waves_at(op.omega)
        ]
        out[body] = np.array([w.data for w in waves]) * phases(omega, side)[:, None, None]
    return out


def coarse_operator(couplings: iso.InterfaceCouplings, omega: float) -> iso.LateralOperator:
    return iso.LateralOperator(couplings, omega * COARSE[2] / (2 * H), p=1, r=1)


def described() -> dict:
    """What the stored data depend on."""
    return {
        "omegas": list(OMEGAS),
        "fine": list(FINE),
        "waves": [list(w) for w in WAVES],
        "receivers": RECEIVERS.tolist(),
        "bodies": {body: list(core) for body, core in BODIES.items()},
        "half_axes": HALF_AXES.tolist(),
        "phase": "zero at the centre of the body",
    }


def measure(problem: Problem) -> dict:
    """The three ways of inverting one body's data."""

    def log(text: str) -> None:
        print(f"  {text}", flush=True)

    record: dict = {
        "omegas": list(OMEGAS),
        "noise": NOISE,
        "real_data": problem.n_data,
        "unknowns": 3 * problem.to_cells.shape[1],
        "alphas": ALPHAS.tolist(),
        "truth": np.round(problem.truth, 5).tolist(),
        "cells": problem.grid.idx.tolist(),
    }
    weight = np.sqrt(np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(problem.truth)))[:, None]
    nearest = np.linalg.lstsq(weight * problem.to_cells, weight * problem.truth.reshape(-1, 3), rcond=None)[
        0
    ]
    at_nearest = problem.scatterings(problem.cells(nearest))
    entry = problem.entry(0.0, problem.cells(nearest), problem.residual(at_nearest))
    record["nearest_nodal_model"] = {k: v for k, v in entry.items() if k not in ("alpha", "model")}
    at_truth = problem.scatterings(problem.truth)
    entry = problem.entry(0.0, problem.truth, problem.residual(at_truth))
    record["misfit_of_the_truth"] = entry["misfit_over_data"]

    def grid_error(waves: list[list[LinearisedScattering]]) -> float:
        """The inversion grid's data against the clean ones, over the noise, root mean square."""
        each = [
            np.array([w.data for w in at]).ravel() - d.ravel()
            for at, d in zip(waves, problem.clean, strict=True)
        ]
        return float(np.linalg.norm(problem.weigh(each)) / math.sqrt(problem.n_data))

    record["discretisation_over_noise"] = grid_error(at_truth)
    means = problem.truth * np.array([1.0, 0.0, 0.0, 0.0])[:, None]
    record["discretisation_over_noise_uniform_cells"] = grid_error(problem.scatterings(means))

    nothing = problem.scatterings(np.zeros_like(problem.truth))
    j0, target = problem.jacobian(nothing), -problem.residual(nothing)
    linear = problem.weigh(
        [np.array([w.jvp(problem.truth * problem.core) for w in at]).ravel() for at in nothing]
    )
    at = problem.weigh([d.ravel() for d in problem.clean])
    record["single_scattering_error_of_the_data"] = float(np.linalg.norm(linear - at) / np.linalg.norm(at))
    log(
        f"truth: misfit {record['misfit_of_the_truth']:.3f}; single scattering misses the data by "
        f"{record['single_scattering_error_of_the_data']:.3f}"
    )

    paths = {}
    paths["born"] = [
        problem.entry(alpha, problem.cells(m), j0 @ m.ravel() - target)
        for alpha in ALPHAS
        for m in [problem.step(j0, target, alpha)]
    ]
    for name, full in (("born jacobian", False), ("full", True)):
        log(name)
        problem.solves, t0 = 0, time.perf_counter()
        paths[name] = invert(problem, full, j0)
        record.setdefault("cost", {})[name] = {
            "solves": problem.solves,
            "seconds": round(time.perf_counter() - t0),
        }
    reachable = record["misfit_of_the_truth"]
    record["ways"] = {
        name: {"chosen": chosen(path, reachable), "path": path} for name, path in paths.items()
    }
    for way in record["ways"].values():  # the models of the chosen solutions only
        for i, e in enumerate(way["path"]):
            if i not in way["chosen"].values():
                del e["model"]
    for name, way in record["ways"].items():
        for rule, i in way["chosen"].items():
            e = None if i is None else way["path"][i]
            print(name, rule, None if e is None else {k: v for k, v in e.items() if k != "model"})
    return record


def main() -> None:
    bodies = sys.argv[1:] or list(BODIES)
    if not set(bodies) <= set(BODIES):
        raise SystemExit(
            f"{Path(__file__).name}: the bodies are {', '.join(BODIES)}; got {' '.join(bodies)}."
        )
    start = time.perf_counter()

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    couplings = iso.InterfaceCouplings(
        grid_of(*FINE[:2]), window=isp.Window(0.25), radius=8.0, depth_radius=4.0, split=True, workers=8
    )
    log("set-up")
    stored = json.loads(DATA.read_text()) if DATA.exists() else {}
    fresh = stored.get("described") != described()
    # the builds do not depend on one another, and each uses about one core
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        coarse = [
            pool.submit(coarse_operator, on_grid(couplings, grid_of(*COARSE[:2])), omega)
            for omega in OMEGAS
        ]
        fine = [pool.submit(true_data, couplings, omega) for omega in OMEGAS] if fresh else []
        ops = [f.result() for f in coarse]
        log("operators of the coarse grid")
        if fresh:
            made = [f.result() for f in fine]
            parts = {b: [np.stack([d[b].real, d[b].imag], -1).tolist() for d in made] for b in BODIES}
            stored = {"described": described(), "data": parts}
            DATA.write_text(json.dumps(stored) + "\n")
            log("data")
    points = 2 * H / COARSE[2] * RECEIVERS - np.array([0.0, H, H])
    rows = [receiver_rows(op, points, workers=WORKERS) for op in ops]
    log("receivers of the coarse grid")
    for body in bodies:
        log(f"the {body} body")
        clean = [np.array(d) @ np.array([1.0, 1.0j]) for d in stored["data"][body]]
        measured = measure(Problem(ops, rows, clean, np.array(BODIES[body])))
        record = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps(record | {body: measured}) + "\n")
    log("done")


if __name__ == "__main__":
    main()
