#!/usr/bin/env python3
"""Are the error bars of the slow body too short, or was its draw of the noise unlucky?

``measure_inversion_outline.py`` leaves the bars of the slow body 1.4 times too short in the means over
cells, from one draw of the noise. Here the same inversion is made for that draw (number 0) and for DRAWS
fresh ones. The data are linear around the model found there, so that one Jacobian serves all draws; the
numbers of the outline are chosen and averaged anew for each. For CHECKED of the fresh draws the solver is
then run at the model found, to see how far the model still moves.

For fixed numbers of the outline the model is linear in the data, so its error is a sum of four: that of
the noise; that of the ``description``, which draws the model away from the true body; that of the
``grid``, as the data were made on a finer one; and that of the ``curvature``, as they are not quite
linear. The last three are the same for all draws. They are given for the three bodies, at the numbers
sampled in measure_inversion_outline.json.

In the ``control`` the part of the grid is taken out of the data of the slow body, and CONTROL fresh draws
are inverted again.

Run: PYTHONPATH=. OMP_NUM_THREADS=1 python scripts/measure_inversion_noise.py (needs
measure_inversion_outline.json); writes measure_inversion_noise.json beside it.
"""

import json
import multiprocessing
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion
import measure_inversion_outline as outline
from measure_inversion_angles_frequencies import GRID
from measure_inversion_descriptions import Seen, operators, seen_from

OUT = Path(__file__).with_suffix(".json")
BODY = "slow"
DRAWS = 15
CHECKED = 2
CONTROL = 7  # fresh draws without the grid's part of the data
WORKERS = 8
ROUNDS, INNER = (100, 250), 50  # shorter chains than for one body: the draws are averaged


def rms(x: NDArray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def one_draw(seen: Seen, truth: NDArray, start: NDArray) -> dict:
    """The average over the numbers for one draw of the noise."""
    outline.ROUNDS, outline.INNER = ROUNDS, INNER
    grid = outline.grid_of(*GRID)
    best, bend = outline.most_probable(grid, seen, start)
    with ThreadPoolExecutor(1) as pool:
        chains, agreement = outline.sampled(
            lambda w: outline.log_probability(grid, seen, w), best, bend, pool
        )
    ws = chains.reshape(-1, chains.shape[-1])
    ws = ws[np.linspace(0, len(ws) - 1, outline.DRAWS).round().astype(int)]
    mean, covariance, _ = outline.average(grid, seen, ws)
    means = inversion.nodes_to_cells(*GRID[:2])[::4]
    c = covariance.reshape(len(truth), 3, len(truth), 3)
    sd = [np.sqrt(np.einsum("ci,ij,cj->c", means, c[:, a, :, a], means, optimize=True)) for a in range(3)]
    e = mean - truth.ravel()
    return agreement | {
        "best": best,
        "samples": ws,
        "model": mean,
        "node_sd": np.sqrt(np.diag(covariance)),
        "joint": float(e @ np.linalg.solve(covariance, e) / e.size),
        "cell_error": means @ e.reshape(-1, 3),
        "cell_sd": np.array(sd).T,
    }


def summary(error: NDArray, sd: NDArray) -> dict:
    """Errors and bars, (draws, values); the draws are independent, the values of one draw are not."""
    n = len(error)
    ratio = error / sd
    square = np.mean(ratio**2, axis=1)

    def with_error(x: NDArray) -> list[float]:
        return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))]

    scatter = error.var(axis=0, ddof=1)
    same = np.mean(error.mean(axis=0) ** 2 - scatter / n)  # without the part of the noise left in the mean
    return {
        "rms_error": rms(error),
        "rms_sd": rms(sd),
        "error_over_sd_by_draw": np.sqrt(square).tolist(),
        "mean_square_of_error_over_sd": with_error(square),
        "within_one": with_error(np.mean(np.abs(ratio) < 1, axis=1)),
        "within_two": with_error(np.mean(np.abs(ratio) < 2, axis=1)),
        "rms_error_that_changes_with_the_noise": float(np.sqrt(scatter.mean())),
        "rms_error_the_same_for_all": float(np.sqrt(max(same, 0.0))),
    }


def parts(grid: outline.Grid, j: NDArray, truth: NDArray, causes: dict, ws: NDArray) -> dict:
    """The error at the nodes from the description and from each part of the data, at fixed numbers."""

    def model(wanted: NDArray) -> NDArray:
        seen = seen_from(j, wanted)
        return np.mean([outline.at(grid, seen, w).mean for w in ws], axis=0)

    out = {"description": model(j @ truth.ravel()) - truth.ravel()}
    return out | {k: model(v) for k, v in causes.items()}


class Setting:
    """A body's data, linear around the model stored for it."""

    def __init__(self, body: str, ops: list, rows: list, stored: dict, before: dict) -> None:
        clean = [np.array(d) @ np.array([1.0, 1.0j]) for d in stored["data"][body]]
        self.problem = problem = inversion.Problem(ops, rows, clean, np.array(inversion.BODIES[body]))
        norm = np.sqrt(np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(problem.truth)))[:, None]
        true = norm * problem.truth.reshape(-1, 3)
        self.truth = np.linalg.lstsq(norm * problem.to_cells, true, rcond=None)[0]
        exact, seen = (problem.weigh([d.ravel() for d in x]) for x in (problem.clean, problem.observed))
        self.noise = seen - exact
        self.m = np.array(before["model"])
        self.samples = np.array(before["samples"])
        waves = problem.scatterings(problem.cells(self.m))
        self.j = problem.jacobian(waves)
        self.linear = exact - (problem.residual(waves) + seen) + self.j @ self.m.ravel()  # without noise
        at_truth = problem.residual(problem.scatterings(problem.cells(self.truth))) + seen
        self.grid = exact - at_truth
        self.curvature = self.linear - self.j @ self.truth.ravel() - self.grid
        means = problem.to_cells[::4]
        self.cells = np.max(np.abs(means @ self.truth), axis=1) > 0.1

    def parts(self, grid: outline.Grid) -> dict:
        causes = {"grid": self.grid, "curvature": self.curvature, "noise": self.noise}
        split = parts(grid, self.j, self.truth, causes, self.samples[::4])
        means = self.problem.to_cells[::4]
        return {
            "data_over_noise": {k: rms(causes[k]) for k in ("grid", "curvature")},
            "rms_error_in_the_cells": {
                k: rms((means @ v.reshape(-1, 3))[self.cells]) for k, v in split.items()
            },
        }


def main() -> None:
    start = time.perf_counter()
    cases = sys.argv[1:] or ["parts", "draws", "control"]

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    outlined = json.loads(outline.OUT.read_text())
    stored = json.loads(inversion.DATA.read_text())
    if stored["described"] != json.loads(json.dumps(inversion.described())):
        raise SystemExit(f"{inversion.DATA}: made with other settings; run measure_interface_inversion.py.")
    ops, rows = zip(*operators(), strict=True)
    inversion.COARSE, inversion.WORKERS = GRID, WORKERS
    record = json.loads(OUT.read_text()) if OUT.exists() else {}
    grid = outline.grid_of(*GRID)
    for body in [b for b in inversion.BODIES if b != BODY and "parts" in cases]:
        other = Setting(body, list(ops), list(rows), stored, outlined[body])
        record.setdefault("parts", {})[body] = other.parts(grid)
        log(f"{body}: {record['parts'][body]}")
    here = Setting(BODY, list(ops), list(rows), stored, outlined[BODY])
    if "parts" in cases:
        record.setdefault("parts", {})[BODY] = here.parts(grid)
        log(f"{BODY}: {record['parts'][BODY]}")
    if "draws" in cases:
        record |= draws(here, grid, outlined[BODY], DRAWS, CHECKED, log)
    if "control" in cases:
        here.linear = here.linear - here.grid
        record["control"] = draws(here, grid, outlined[BODY], CONTROL, 0, log)
    OUT.write_text(json.dumps(record) + "\n")


def draws(
    here: Setting, grid: outline.Grid, before: dict, count: int, checked: int, log: Callable[[str], None]
) -> dict:
    """The inversions for the first draw and the fresh ones."""
    problem, truth, m = here.problem, here.truth, here.m
    noises = [here.noise]
    noises += [np.random.default_rng([7, i]).normal(size=problem.n_data) for i in range(1, count + 1)]
    w0 = np.median(here.samples, axis=0)
    seens = [seen_from(here.j, here.linear + n) for n in noises]
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(one_draw, seen, truth, w0) for seen in seens]
        got = []
        for i, job in enumerate(jobs):
            got.append(job.result())
            log(f"draw {i}: spread {got[-1]['spread_of_chains']:.3f}, joint {got[-1]['joint']:.2f}")
    cells, nodes = here.cells, np.max(np.abs(truth), axis=1) > 0.1
    record: dict = {
        "body": BODY,
        "fresh_draws": count,
        "spread_of_chains": [g["spread_of_chains"] for g in got],
        "joint": [g["joint"] for g in got],
        "draw_0_against_the_stored_model": {
            "rms_difference": rms(got[0]["model"] - m.ravel()),
            "rms_sd": [rms(got[0]["node_sd"]), rms(np.array(before["sd"]))],
        },
    }
    fresh = got[1:]
    for where, inside in (("in_the_body", cells), ("outside", ~cells)):
        pair = [np.array([g[k][inside].ravel() for g in fresh]) for k in ("cell_error", "cell_sd")]
        record[f"cells_{where}"] = summary(*pair)
        old = [got[0][k][inside].ravel() for k in ("cell_error", "cell_sd")]
        record[f"cells_{where}"]["draw_0"] = [rms(old[0]), rms(old[1]), rms(old[0] / old[1])]
    at_nodes = [
        np.array([(g["model"] - truth.ravel()).reshape(-1, 3)[nodes].ravel() for g in fresh]),
        np.array([g["node_sd"].reshape(-1, 3)[nodes].ravel() for g in fresh]),
    ]
    record["nodes_in_the_body"] = summary(*at_nodes)
    checks = []
    for i in range(1, checked + 1):
        found = got[i]["model"].reshape(-1, 3)
        waves = problem.scatterings(problem.cells(found))
        again = problem.jacobian(waves)
        # the residual is data less observed data of draw 0
        wanted = again @ found.ravel() - problem.residual(waves) - noises[0] + noises[i]
        seen = seen_from(again, wanted)
        ws = got[i]["samples"][::4]
        moved = np.mean([outline.at(grid, seen, w).mean for w in ws], axis=0)
        same = np.mean([outline.at(grid, seens[i], w).mean for w in ws], axis=0)
        checks.append(rms((moved - same) / got[i]["node_sd"]))
        log(f"draw {i}: another turn of the solver moves the model by {checks[-1]:.3f} s.d.")
    record["moved_by_another_turn_in_sd"] = checks
    record["cells_in_the_body_by_draw"] = {
        k: [np.round(g[k][cells], 4).tolist() for g in got] for k in ("cell_error", "cell_sd")
    }
    return record


if __name__ == "__main__":
    main()
