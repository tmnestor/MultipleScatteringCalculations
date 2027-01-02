#!/usr/bin/env python3
"""Does a finer grid of the inversion repair the error bars of the slow body?

``measure_inversion_noise.py`` traced them to the grid of the inversion, cells of 0.267 km, whose error the
bars do not know. Here the cells are of 0.2 km. The data so far came from cells of 0.2 km as well, which
would hide the error of the grid and not remove it, so they are made anew from cells of 0.133 km. With
them the bodies are inverted on both grids, for the draw of the noise used so far (number 0) and for fresh
ones. Otherwise all is as in measure_inversion_noise.py: the data are linear around the model that
measure_inversion_outline.py found, and the numbers of the outline are chosen and averaged for each draw.

The probability of the numbers is calculated in the directions that the data see (``Fast``): with 4563
unknowns whole matrices would take twenty times as long as with the 1701 of the coarser grid.

Run: PYTHONPATH=. python scripts/measure_inversion_finer.py [data] [0.267] [0.2];
writes measure_inversion_finer_data.json (the data without noise) and measure_inversion_finer.json beside
it.
"""

import json
import multiprocessing
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion
import measure_inversion_averaging as averaging
import measure_inversion_noise as noise
import measure_inversion_outline as outline

from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.interface_gradient import LinearisedScattering, receiver_rows

OUT = Path(__file__).with_suffix(".json")
DATA = OUT.with_name("measure_inversion_finer_data.json")
FINEST = (18, 12, 2.4 / 18)  # of the data: cells across, cells deep, side in km
GRIDS = {"0.267": (10, 8, 0.8 / 3), "0.2": (14, 10, 0.2)}  # of the inversion
FRESH = {"slow": 7, "moderate": 3, "strong": 3}  # draws of the noise besides the first
LEFT_OUT = 1.0, 0.1  # sum of the eigenvalues of the directions left out, for the samples and the average
TURNS = 2  # of the solver for each body and grid
CONTROL = "slow"
WORKERS = 8


def couplings() -> iso.InterfaceCouplings:
    """The set-up for the grid of the data, which serves the smaller ones too."""
    return iso.InterfaceCouplings(
        inversion.grid_of(*FINEST[:2]),
        window=isp.Window(0.25),
        radius=8.0,
        depth_radius=4.0,
        split=True,
        workers=WORKERS,
    )


def receivers(side: float) -> NDArray:
    """Where the receivers are on a grid of these cells."""
    return 2 * inversion.H / side * inversion.RECEIVERS - np.array([0.0, inversion.H, inversion.H])


def operator(
    c: iso.InterfaceCouplings, grid: tuple[int, int, float], omega: float
) -> tuple[iso.LateralOperator, NDArray]:
    """A grid's coupling at one frequency, in single precision, and its map to the receivers."""
    across, deep, side = grid
    cells = inversion.on_grid(c, inversion.grid_of(across, deep))
    op = iso.LateralOperator(cells, omega * side / (2 * inversion.H), p=1, r=1, single=True)
    with iso._one_blas_thread():  # in each of the processes
        return op, receiver_rows(op, receivers(side), workers=WORKERS)


def data_of(
    op: iso.LateralOperator, rows: NDArray, grid: tuple[int, int, float], omega: float
) -> dict[str, NDArray]:
    """Each body's data without noise at one frequency, (waves, receivers, 3); the waves have phase zero at
    the centre of the body."""
    side = grid[2]
    profile = inversion.means_of_the_truth(op.grid, 2 * inversion.H / side, 1)[:, :, None]

    def one(job: tuple[str, tuple[float, float, str]]) -> NDArray:
        model = profile * np.array(inversion.BODIES[job[0]])
        return LinearisedScattering(op, model, *job[1], receivers(side), tol=1e-6, rows=rows).data

    waves = inversion.waves_at(op.omega)
    with threadpool_limits(1), ThreadPoolExecutor(WORKERS) as pool:
        got = np.array(list(pool.map(one, [(body, w) for body in inversion.BODIES for w in waves])))
    got = got.reshape(len(inversion.BODIES), len(waves), -1, 3)
    return dict(zip(inversion.BODIES, got * inversion.phases(omega, side)[:, None, None], strict=True))


def described() -> dict:
    return inversion.described() | {"fine": list(FINEST)}


def make_data(c: iso.InterfaceCouplings, log: Callable[[str], None]) -> None:
    made = []
    for omega in inversion.OMEGAS:
        op, rows = operator(c, FINEST, omega)
        log(f"{omega} rad/s: operator of the data")
        made.append(data_of(op, rows, FINEST, omega))
        log("data")
    parts = {b: [np.stack([d[b].real, d[b].imag], -1).tolist() for d in made] for b in inversion.BODIES}
    DATA.write_text(json.dumps({"described": described(), "data": parts}) + "\n")


def sines(n: int) -> tuple[NDArray, NDArray]:
    """The eigenvectors and eigenvalues of the second difference of n values between two zeros."""
    k = np.arange(1, n + 1)
    return np.sqrt(2 / (n + 1)) * np.sin(np.pi * np.outer(k, k) / (n + 1)), 2 - 2 * np.cos(
        np.pi * k / (n + 1)
    )


@dataclass
class Fast:
    """The data in the directions that they see: c = F^T m + noise of unit variance.

    With the covariance C = K x S of ``outline`` all that the numbers need is 1 + F^T C F. Its part from
    a^2 h Q h is the square of Q^(1/2) h F, and Q^(1/2) is a sine transform along each axis.
    """

    grid: outline.Grid
    f: NDArray  # F, (nodes, 3, directions)
    c: NDArray
    rest: float  # |y|^2 - |c|^2
    count: int

    def __post_init__(self) -> None:
        self.inner = [len(np.unique(x.round(9))) for x in self.grid.nodes.T]  # along z, x and y
        self.axes = [sines(n) for n in self.inner]
        z, x, y = (value for _, value in self.axes)
        root = 1 / (z[:, None, None] + x[None, :, None] + y[None, None, :])
        self.root = (root / np.sqrt(np.mean(np.diag(self.transform(np.eye(len(self.f)), root**2)))))[
            ..., None
        ]
        n, _, r = self.f.shape
        whole = self.half(self.f.reshape(n, -1)).reshape(n, 3, r)
        self.smooth_pairs, self.plain_pairs = (
            np.array([self.pair(v, a, b) for a, b in averaging.PAIRS]) for v in (whole, self.f)
        )

    @staticmethod
    def pair(v: NDArray, a: int, b: int) -> NDArray:
        k = v[:, a].T @ v[:, b]
        return k if a == b else k + k.T

    def transform(self, v: NDArray, weight: NDArray | None = None) -> NDArray:
        """The sine transform of the columns of v; with a weight, weighted and transformed back."""
        z, x, y = (vector for vector, _ in self.axes)
        v = v.reshape(*self.inner, -1)
        for _ in range(1 if weight is None else 2):
            v = np.tensordot(z, v, axes=(1, 0))
            v = np.einsum("ij,zjyk->ziyk", x, v, optimize=True)
            v = np.einsum("ij,zxjk->zxik", y, v, optimize=True)
            if weight is not None:
                v, weight = v * weight[..., None], np.ones_like(weight)
        return v.reshape(len(self.grid.nodes), -1)

    def half(self, v: NDArray) -> NDArray:
        """Something whose square is v^T Q v."""
        return (self.transform(v).reshape(*self.inner, -1) * self.root).reshape(len(v), -1)

    def small(self, w: NDArray) -> NDArray:
        """The triangular factor of 1 + F^T C F."""
        n, _, r = self.f.shape
        s = outline.TOGETHER.covariance(w[outline.SHAPE :])
        f = np.einsum("nar,ab->nbr", self.f, np.linalg.cholesky(s), optimize=True).reshape(n, -1)
        h = outline.outline(self.grid.nodes, w)
        p = self.grid.fitted(outline.outline(self.grid.points, w))
        inside = np.exp(w[7]) * self.half(h[:, None] * f).reshape(-1, r)
        parts = np.concatenate([inside, (p @ f).reshape(3, r)])
        weights = np.array([s[pair] for pair in averaging.PAIRS])
        k = parts.T @ parts
        k += np.tensordot(np.exp(2 * w[8]) * weights, self.smooth_pairs, axes=1)
        k += np.tensordot(outline.LEAST**2 * weights, self.plain_pairs, axes=1)
        k[np.diag_indices(r)] += 1
        return np.linalg.cholesky(k)

    def log_probability(self, w: NDArray) -> float:
        """As ``outline.log_probability``."""
        if np.max(np.abs(w)) > 30:
            return -np.inf
        try:
            low = self.small(w)
        except np.linalg.LinAlgError:
            return -np.inf
        u = scipy.linalg.solve_triangular(low, self.c, lower=True, check_finite=False)
        value = -0.5 * self.count * np.log(self.rest + u @ u) - np.sum(np.log(np.diag(low)))
        return float(value) + outline.weight(w)

    def average(self, ws: NDArray, means: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """The model averaged over the samples, (nodes, 3), and its variance at the nodes and in the means
        over cells."""
        n, _, r = self.f.shape
        found, at_nodes, in_cells = [], np.zeros((n, 3)), np.zeros((len(means), 3))
        for w in ws:
            s, k, low = (
                outline.TOGETHER.covariance(w[outline.SHAPE :]),
                outline.between_nodes(self.grid, w),
                self.small(w),
            )
            cf = k @ np.einsum("nar,ab->nbr", self.f, s, optimize=True).reshape(n, -1)
            cf = scipy.linalg.solve_triangular(low, cf.reshape(-1, r).T, lower=True).T  # C F low^-T
            u = scipy.linalg.solve_triangular(low, self.c, lower=True)
            s2 = (self.rest + u @ u) / (self.count - 2) / len(ws)
            found.append((cf @ u).reshape(n, 3))
            at_nodes += s2 * (np.outer(np.diag(k), np.diag(s)) - np.sum(cf**2, axis=1).reshape(n, 3))
            seen = (means @ cf.reshape(n, -1)).reshape(-1, 3, r)
            before = np.einsum("cn,cn->c", means @ k, means)
            in_cells += s2 * (np.outer(before, np.diag(s)) - np.sum(seen**2, axis=2))
        models = np.array(found)
        at_nodes += models.var(axis=0)
        in_cells += np.einsum("cn,snb->scb", means, models, optimize=True).var(axis=0)
        return models.mean(axis=0), at_nodes, in_cells


@dataclass
class Directions:
    """What the Jacobian sees, whatever the data."""

    f: NDArray
    take: NDArray  # from J^T y to c

    def of(self, j: NDArray, wanted: NDArray) -> tuple[NDArray, float]:
        c = self.take @ (j.T @ wanted)
        return c, float(wanted @ wanted - c @ c)


def directions(j: NDArray, grid: outline.Grid, left_out: tuple[float, ...] = LEFT_OUT) -> list[Directions]:
    """The eigenvectors of R J^T J R that matter, R^2 = Q + LEAST^2 a covariance as rough as any here."""
    value, vector = np.linalg.eigh(grid.smooth)
    size = np.sqrt(value + outline.LEAST**2)
    root, back = (vector * size) @ vector.T, (vector / size) @ vector.T
    n = len(root)
    jr = np.einsum("dna,nm->dma", j.reshape(len(j), n, 3), root, optimize=True).reshape(len(j), -1)
    value, vector = np.linalg.eigh(jr @ jr.T if len(j) < 3 * n else jr.T @ jr)
    both = vector if len(j) >= 3 * n else None  # of the unknowns, or of the data
    out = []
    for least in left_out:
        keep = (np.cumsum(np.maximum(value, 0)) > least) & (value > 0)
        kept = np.sqrt(value[keep])
        v = jr.T @ vector[:, keep] / kept if both is None else both[:, keep]
        v = v.reshape(n, 3, -1)
        f = np.einsum("nm,mar->nar", back, v * kept, optimize=True)
        take = np.einsum("nm,mar->nar", root, v / kept, optimize=True)
        out.append(Directions(f, take.reshape(3 * n, -1).T))
    return out


@dataclass
class Draw:
    """All that the inversion of one draw of the noise needs, for a process of its own."""

    which: tuple[int, int, float]
    data: list[tuple[NDArray, NDArray, float]]  # F, c and the rest, for the samples and the average
    count: int
    truth: NDArray
    best: NDArray
    bend: NDArray


def one_draw(draw: Draw) -> dict:
    """The average over the numbers for one draw of the noise; as ``noise.one_draw``."""
    outline.ROUNDS, outline.INNER = noise.ROUNDS, noise.INNER
    grid, truth = outline.grid_of(*draw.which), draw.truth
    fast, fine = (Fast(grid, *d, draw.count) for d in draw.data)
    means = inversion.nodes_to_cells(*draw.which[:2])[::4]
    with ThreadPoolExecutor(1) as pool:
        best = averaging.most_probable(fast.log_probability, draw.best, pool)
        chains, agreement = outline.sampled(fast.log_probability, best, draw.bend, pool)
    ws = chains.reshape(-1, chains.shape[-1])
    ws = ws[np.linspace(0, len(ws) - 1, outline.DRAWS).round().astype(int)]
    model, at_nodes, in_cells = fine.average(ws, means)
    return agreement | {
        "samples": ws,
        "model": model,
        "node_sd": np.sqrt(at_nodes),
        "cell_error": means @ (model - truth),
        "cell_sd": np.sqrt(in_cells),
    }


def slope(target: Callable[[NDArray], float], w: NDArray) -> NDArray:
    return np.array([(target(w + h) - target(w - h)) / 2e-3 for h in 1e-3 * np.eye(len(w))])


def model(grid: outline.Grid, there: Directions, j: NDArray, wanted: NDArray, ws: NDArray) -> NDArray:
    """The model for these data at fixed numbers, averaged over them; linear in the data."""
    c, rest = there.of(j, wanted)
    fast = Fast(grid, there.f, c, rest, len(j))
    return fast.average(ws, np.zeros((1, len(grid.nodes))))[0]


def between_grids(model: NDArray, old: tuple[int, int, float], new: tuple[int, int, float]) -> NDArray:
    """A model at the nodes of one grid, linear between them and zero outside, at the nodes of another."""
    across, deep, side = old
    z, x = (side * (np.arange(n + 1) - n / 2) for n in (deep, across))
    whole = np.zeros((len(z), len(x), len(x), 3))
    whole[1:-1, 1:-1, 1:-1] = model.reshape(deep - 1, across - 1, across - 1, 3)
    return RegularGridInterpolator((z, x, x), whole, bounds_error=False, fill_value=0.0)(
        outline.nodes_of(*new)
    )


def turned(
    body: str,
    which: tuple[int, int, float],
    grid: outline.Grid,
    made: list[tuple[iso.LateralOperator, NDArray]],
    stored: dict,
    log: Callable[[str], None],
) -> tuple[noise.Setting, list[Directions], NDArray, NDArray]:
    """The data of one body, linear around its model on this grid: a turn of the solver at the model of the
    coarser grid, the most probable numbers, and a turn at their model. Also those numbers and the curvature
    there."""
    before = json.loads(outline.OUT.read_text())[body]
    at = {"model": np.array(before["model"]), "samples": before["samples"]}
    if which != outline.GRID:
        at["model"] = between_grids(at["model"], outline.GRID, which)
    best = np.median(np.array(before["samples"]), axis=0)
    for turn in range(TURNS):
        with threadpool_limits(1):  # the solves run side by side
            here = noise.Setting(body, [op for op, _ in made], [rows for _, rows in made], stored, at)
        there = directions(here.j, grid)
        off = {"grid": noise.rms(here.grid), "curvature": noise.rms(here.curvature)}
        log(f"{body}: turn {turn + 1}, {[d.f.shape[2] for d in there]} directions, data over noise {off}")
        fast, fine = (Fast(grid, d.f, *d.of(here.j, here.linear + here.noise), len(here.j)) for d in there)
        with threadpool_limits(1), ThreadPoolExecutor(WORKERS) as pool:
            best = averaging.most_probable(fast.log_probability, best, pool)
        at["model"] = fine.average(best[None], np.zeros((1, len(grid.nodes))))[0]
    bend = outline.curvature(lambda w: slope(fast.log_probability, w), best)
    log(f"{body}: numbers {dict(zip(outline.NAMES, best.round(3).tolist(), strict=False))}")
    return here, there, best, bend


def inverted(
    which: tuple[int, int, float],
    made: list[tuple[iso.LateralOperator, NDArray]],
    stored: dict,
    log: Callable[[str], None],
) -> dict:
    """Every body on one grid, for the first draw of the noise and the fresh ones.

    In the control the slow body is replaced by the outline nearest to it, in linear theory, so that the
    description has the right form. ``made`` are the operators and the maps to the receivers at each
    frequency; the list is emptied once they are not needed, for the sampling needs the memory."""
    inversion.COARSE, inversion.WORKERS = which, WORKERS
    grid, to_cells = outline.grid_of(*which), inversion.nodes_to_cells(*which[:2])
    norm = np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(to_cells) // 4)[:, None]
    record: dict = {"grid": list(which), "unknowns": 3 * len(grid.nodes)}
    jobs: dict[str, list[Draw]] = {}
    causes: dict[str, tuple] = {}
    for body, fresh in FRESH.items():
        here, there, best, bend = turned(body, which, grid, made, stored, log)
        draws = [here.noise]
        draws += [np.random.default_rng([7, k]).normal(size=len(here.j)) for k in range(1, fresh + 1)]
        form = outline.nearest_outline(grid, here.truth[:, 1], to_cells, best)
        record[body] = {"misfit_of_form": outline.misfit_of_form(grid, here.truth[:, 1], to_cells, best)}
        truths = {body: here.truth}
        if body == CONTROL:
            truths["control"], record["control"] = np.repeat(form[:, None], 3, axis=1), {}
        for name, truth in truths.items():
            linear = here.linear + here.j @ (truth - here.truth).ravel()
            jobs[name] = [
                Draw(
                    which,
                    [(d.f, *d.of(here.j, linear + n)) for d in there],
                    len(here.j),
                    truth,
                    best,
                    bend,
                )
                for n in draws
            ]
            parts = {"grid": here.grid, "curvature": here.curvature, "noise": here.noise}
            causes[name] = (there[1], here.j, parts)
            record[name] |= {
                "data_over_noise": {k: noise.rms(parts[k]) for k in ("grid", "curvature")},
                "truth": truth.tolist(),
                "size": float(np.sum(norm * (to_cells @ truth) ** 2)),
                "cells": here.cells.tolist(),
            }
    made.clear()
    del here
    spawn = multiprocessing.get_context("spawn")
    with iso._one_blas_thread(), ProcessPoolExecutor(WORKERS, mp_context=spawn) as pool:
        waiting = {name: [pool.submit(one_draw, job) for job in of] for name, of in jobs.items()}
        for name, of in waiting.items():
            got = [job.result() for job in of]
            record[name] |= judged(got, record[name], which, norm)
            there, j, parts = causes[name]
            truth, cells = np.array(record[name]["truth"]), np.array(record[name]["cells"])
            ws = got[0]["samples"][::4]
            split = {"description": model(grid, there, j, j @ truth.ravel(), ws) - truth}
            split |= {k: model(grid, there, j, v, ws) for k, v in parts.items()}
            record[name]["rms_error_in_the_cells"] = {
                k: noise.rms((to_cells[::4] @ v)[cells]) for k, v in split.items()
            }
            hidden = ("truth", "cells", *KEPT)
            log(f"{name}: " + str({k: v for k, v in record[name].items() if k not in hidden}))
    return record


def judged(got: list[dict], of: dict, which: tuple[int, int, float], norm: NDArray) -> dict:
    """The errors of all draws against their bars."""
    truth, cells = np.array(of["truth"]), np.array(of["cells"])
    nodes = np.max(np.abs(truth), axis=1) > 0.1
    to_cells = inversion.nodes_to_cells(*which[:2])
    errors = [to_cells @ (g["model"] - truth) for g in got]
    out = {
        "draws": len(got),
        "spread_of_chains": [g["spread_of_chains"] for g in got],
        "model_error": [float(np.sqrt(np.sum(norm * e**2) / of["size"])) for e in errors],
    }
    for where, inside in (("in_the_body", cells), ("outside", ~cells)):
        out[f"cells_{where}"] = noise.summary(
            *(np.array([g[k][inside].ravel() for g in got]) for k in ("cell_error", "cell_sd"))
        )
    out["nodes_in_the_body"] = noise.summary(
        np.array([(g["model"] - truth)[nodes].ravel() for g in got]),
        np.array([g["node_sd"][nodes].ravel() for g in got]),
    )
    return out | {k: np.round(got[0][v], 4).tolist() for k, v in KEPT.items()}


KEPT = {"model": "model", "sd": "node_sd", "samples": "samples"}  # of the first draw


def main() -> None:
    start = time.perf_counter()
    cases = sys.argv[1:] or ["data", *GRIDS]

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    c = couplings()
    log("set-up")
    if "data" in cases:
        make_data(c, log)
    stored = json.loads(DATA.read_text())
    if stored["described"] != json.loads(json.dumps(described())):
        raise SystemExit(f"{DATA}: made with other settings; run {Path(__file__).name} data.")
    for name in [name for name in GRIDS if name in cases]:
        made = [operator(c, GRIDS[name], omega) for omega in inversion.OMEGAS]
        log(f"operators of the cells of {name} km")
        got = inverted(GRIDS[name], made, stored, log)
        record = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps(record | {name: got}) + "\n")


if __name__ == "__main__":
    main()
