"""A description of a body by an outline that the data find: values inside, almost no change outside.

The descriptions of ``measure_inversion_averaging.py`` treat all places alike, so that the error bars are
short in the body and long outside it. Here a body has an outline, on the same grid and for the same data.

THE DESCRIPTION. Before the data, the unknowns m (nodes, and lambda, mu, rho at each) are Gaussian with
the covariance s^2 K x S, S between the three parameters as in ``together`` there (three sizes and a
correlation matrix), and between the nodes

    K = p p^T + a^2 H Q H + b^2 Q + e^2.

The outline is h(x) = (1 - tanh((rho - 1) c / w)) / 2, rho the distance from the centre in an ellipsoid of
three half-axes along z, x and y, c their geometric mean and w the width of the edge. The first term gives
one value of each parameter to all of the inside. The second, H the diagonal matrix of h at the nodes and
Q = L^-2 scaled to a mean diagonal of 1, lets the inside vary smoothly by the fraction a. The third lets
any place vary smoothly by b. The last, e = 0.01, keeps K from being singular.

p is h as the grid can hold it. The nodal model nearest to a smooth body is not the body at the nodes: it
overshoots at the edge. So h goes through the same least-squares fit, from its projection on 1, xi_z, xi_x
and xi_y in each cell (27 Gauss points) to the nodes. This is a property of the grid, not of the true
body.

THE NUMBERS are fifteen: the centre, the logarithms of the half-axes, of w, a and b, and the six of S.
Each of the first nine has a Gaussian weight (``MIDDLE``, ``SPREAD``); the six are weighted as there. For
one sample of them everything is Gaussian. Plain chains of Metropolis steps move slowly in fifteen
dimensions. So a cubic is fitted to the logarithms of the probability that they compute, long chains run
on that stand-in at no cost, and their ends are taken or not by the true probability, which keeps the
samples exact.

THE TURNS. The data are linear around the model of the most probable numbers, which the solver with the
exact Jacobian and the choice of the numbers find by turns; the sampling comes after.

WHAT IS COMPARED. The test of ``measure_inversion_averaging.py`` against the true bodies, and the
probability of the data under this description less that under ``together``, each summed over its numbers
in the Gaussian (Laplace) approximation around the greatest. The true bodies are ellipsoids, as is the
outline, so they flatter it. Four more bodies, in linear theory with the moderate body's Jacobian, do not
fit it: ``two`` bodies side by side; a ``bent`` one; the one of ``unlike`` there, whose parameters change
sign and side; and one with a small weak ``satellite``, which an outline could wrongly deny.

``made_up`` tests the method: numbers drawn from their weights, bodies from the description, on 27 nodes.

Run:  PYTHONPATH=. OMP_NUM_THREADS=1 python -u scripts/measure_inversion_outline.py [case ...]
Writes scripts/measure_inversion_outline.json; reads the data of ``measure_interface_inversion.py`` and the
models of ``measure_inversion_averaging.py``.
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
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion
import measure_inversion_averaging as averaging
from measure_inversion_angles_frequencies import GRID
from measure_inversion_descriptions import Seen, nodes_of, operators, seen_from, unlike

OUT = Path(__file__).with_suffix(".json")
NAMES = ("z", "x", "y", "log_z_axis", "log_x_axis", "log_y_axis", "log_edge", "log_inside", "log_anywhere")
MIDDLE = np.array([0.0, 0.0, 0.0, *np.log([0.8, 0.8, 0.8, 0.15, 0.3, 0.05])])
SPREAD = np.array([0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.7, 1.0, 1.0])
START = np.r_[MIDDLE, -0.8, -0.8, -0.8, 2.0, 2.0, 1.0]
LEAST = 0.01  # e
SHAPE = len(MIDDLE)
STEPS = (350, 400)  # of each chain, to shape the steps and to fit the stand-in
ROUNDS = (150, 800)  # of each chain with the stand-in, to fit it again and kept
INNER = 100  # steps on the stand-in between two true probabilities
WIDER = 1.25  # the stand-in's logarithm is divided by this, so that its tails are not too thin
DRAWS = 120
TURNS, SETTLED = 5, 0.2  # of solver and choice; the model moves by less than this many standard deviations
MADE_UP = 160
TOGETHER = averaging.FAMILIES["together"]


@dataclass
class Grid:
    """The nodes, and the fit that takes a function at Gauss points of the cells to the nodes."""

    nodes: NDArray
    points: NDArray
    project: NDArray  # (points of a cell, coefficients)
    back: NDArray  # (nodes, cells and coefficients)
    smooth: NDArray  # Q

    def fitted(self, values: NDArray) -> NDArray:
        """The nodal values of the fit to a function given at the points."""
        return self.back @ (values.reshape(-1, len(self.project)) @ self.project).ravel()


def grid_of(across: int, deep: int, side: float) -> Grid:
    x, weight = np.polynomial.legendre.leggauss(3)
    corner = np.array([deep, across, across])
    cells = (np.array(list(np.ndindex(deep, across, across)), dtype=float) + 0.5) * side - side / 2 * corner
    xi = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    weight = np.einsum("i,j,k->ijk", weight, weight, weight).ravel() / 8
    to_cells = inversion.nodes_to_cells(across, deep)
    norm = np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(cells))
    back = np.linalg.solve(to_cells.T @ (norm[:, None] * to_cells), to_cells.T * norm)
    project = np.c_[np.ones(len(xi)), 3 * xi] * weight[:, None]
    inverse = np.linalg.inv(averaging.smoothness(across, deep))
    smooth = inverse @ inverse
    points = (cells[:, None] + side / 2 * xi[None]).reshape(-1, 3)
    return Grid(nodes_of(across, deep, side), points, project, back, smooth / np.mean(np.diag(smooth)))


def outline(x: NDArray, w: NDArray) -> NDArray:
    rho = np.sqrt(np.sum(((x - w[:3]) / np.exp(w[3:6])) ** 2, axis=1) + 1e-9)
    return 0.5 * (1 - np.tanh((rho - 1) * np.exp(np.mean(w[3:6]) - w[6])))


def between_nodes(grid: Grid, w: NDArray) -> NDArray:
    """K for the first nine numbers."""
    h, p = outline(grid.nodes, w), grid.fitted(outline(grid.points, w))
    k = np.outer(p, p) + np.exp(2 * w[7]) * np.outer(h, h) * grid.smooth + np.exp(2 * w[8]) * grid.smooth
    k[np.diag_indices(len(k))] += LEAST**2
    return k


@dataclass
class At:
    """What the data make of one set of numbers."""

    value: float  # the logarithm of its probability, but for a constant
    mean: NDArray
    low: NDArray  # triangular factor of J^T J + (K x S)^-1
    s2: float
    k: NDArray
    k_inverse: NDArray
    s_inverse: NDArray


def weight(w: NDArray) -> float:
    return TOGETHER.weight(w[SHAPE:]) - 0.5 * float(np.sum(((w[:SHAPE] - MIDDLE) / SPREAD) ** 2))


def at(grid: Grid, seen: Seen, w: NDArray) -> At:
    k, s = between_nodes(grid, w), TOGETHER.covariance(w[SHAPE:])
    low_k, low_s = np.linalg.cholesky(k), np.linalg.cholesky(s)
    half_k, half_s = np.linalg.inv(low_k), np.linalg.inv(low_s)
    k_inverse, s_inverse = half_k.T @ half_k, half_s.T @ half_s
    low = np.linalg.cholesky(seen.normal + np.kron(k_inverse, s_inverse))
    m = scipy.linalg.cho_solve((low, True), seen.b)
    least = seen.square - seen.b @ m
    value = -0.5 * seen.count * np.log(least) - 3 * np.sum(np.log(np.diag(low_k)))
    value -= len(k) * np.sum(np.log(np.diag(low_s))) + np.sum(np.log(np.diag(low)))
    return At(float(value) + weight(w), m, low, least / (seen.count - 2), k, k_inverse, s_inverse)


def log_probability(grid: Grid, seen: Seen, w: NDArray) -> float:
    """``at(...).value`` alone, for the chains.

    The least |r|^2 + m (K x S)^-1 m is the square of the last entry of the triangular factor of the matrix
    bordered by J^T y and |y|^2. Numpy's factorisation, unlike scipy's, lets the other chains run meanwhile.
    """
    if np.max(np.abs(w)) > 9:
        return -np.inf
    try:
        low_k = np.linalg.cholesky(between_nodes(grid, w))
        low_s = np.linalg.cholesky(TOGETHER.covariance(w[SHAPE:]))
        half_k, half_s = np.linalg.inv(low_k), np.linalg.inv(low_s)
        size = len(seen.b)
        whole = np.empty((size + 1, size + 1))
        np.add(seen.normal, np.kron(half_k.T @ half_k, half_s.T @ half_s), out=whole[:size, :size])
        whole[size, :size] = whole[:size, size] = seen.b
        whole[size, size] = seen.square
        ends = np.diag(np.linalg.cholesky(whole))
    except np.linalg.LinAlgError:
        return -np.inf
    value = -seen.count * np.log(ends[-1]) - np.sum(np.log(ends[:-1]))
    value -= 3 * np.sum(np.log(np.diag(low_k))) + len(low_k) * np.sum(np.log(np.diag(low_s)))
    return float(value) + weight(w)


def inverse_of(low: NDArray) -> NDArray:
    half = np.tril(scipy.linalg.lapack.dpotri(low, lower=1)[0])
    return half + np.tril(half, -1).T


def gradient(grid: Grid, seen: Seen, w: NDArray) -> tuple[float, NDArray]:
    here = at(grid, seen, w)
    n = len(here.k)
    inverse, m = inverse_of(here.low).reshape(n, 3, n, 3), here.mean.reshape(n, 3)
    scale = seen.count / (here.s2 * (seen.count - 2))
    # d value = tr(f dK^-1) + tr(g dS^-1); K and S^-1 are cheap: central differences
    f = -0.5 * scale * m @ here.s_inverse @ m.T + 1.5 * here.k
    f -= 0.5 * np.einsum("iajb,ab->ij", inverse, here.s_inverse, optimize=True)
    f = -here.k_inverse @ f @ here.k_inverse
    g = -0.5 * scale * m.T @ here.k_inverse @ m + 0.5 * n * TOGETHER.covariance(w[SHAPE:])
    g -= 0.5 * np.einsum("iajb,ij->ab", inverse, here.k_inverse, optimize=True)
    out = np.empty(len(w))
    for i in range(len(w)):
        h = 1e-4 * (np.arange(len(w)) == i)
        if i < SHAPE:
            change = np.sum(f * (between_nodes(grid, w + h) - between_nodes(grid, w - h)))
        else:
            ends = [np.linalg.inv(TOGETHER.covariance((w + sign * h)[SHAPE:])) for sign in (1, -1)]
            change = np.sum(g * (ends[0] - ends[1]))
        out[i] = (change + weight(w + h) - weight(w - h)) / 2e-4
    return here.value, out


def curvature(slope: Callable[[NDArray], NDArray], w: NDArray) -> NDArray:
    """Minus the second derivatives, from differences of the gradient."""
    rows = [(slope(w + h) - slope(w - h)) / 1e-2 for h in 5e-3 * np.eye(len(w))]
    return -0.5 * (np.array(rows) + np.array(rows).T)


def most_probable(grid: Grid, seen: Seen, start: NDArray) -> tuple[NDArray, NDArray]:
    """The greatest probability, in the scales of the curvature there, and that curvature."""

    def slope(w: NDArray) -> NDArray:
        return gradient(grid, seen, w)[1]

    w = start
    for _ in range(4):
        value, vector = np.linalg.eigh(curvature(slope, w))
        root = vector / np.sqrt(np.maximum(np.abs(value), 0.5))

        def cost(z: NDArray, w: NDArray = w, root: NDArray = root) -> tuple[float, NDArray]:
            try:
                v, g = gradient(grid, seen, w + root @ z)
            except np.linalg.LinAlgError:
                return 1e30, np.zeros(len(z))
            return -v, -root.T @ g

        found = minimize(cost, np.zeros(len(w)), jac=True, method="L-BFGS-B", options={"maxiter": 40})
        w = w + root @ found.x
        if found.nit < 15:
            break
    return w, curvature(slope, w)


def summed(value: float, bend: NDArray, log_norm: float) -> float:
    """The logarithm of the probability summed over the numbers, in the Gaussian approximation."""
    eigenvalues = np.maximum(np.linalg.eigvalsh(bend), 1e-2)
    return value + 0.5 * len(bend) * np.log(2 * np.pi) - 0.5 * float(np.sum(np.log(eigenvalues))) - log_norm


def average(grid: Grid, seen: Seen, ws: NDArray, seed: int = 12) -> tuple[NDArray, NDArray, NDArray]:
    """Mean and covariance of the model averaged over the samples ws, and one model drawn for each."""
    size = len(seen.b)
    rng, within = np.random.default_rng(seed), np.zeros((size, size))
    means, drawn = np.empty((len(ws), size)), np.empty((len(ws), size))
    for i, w in enumerate(ws):
        here = at(grid, seen, w)
        away = scipy.linalg.solve_triangular(here.low, rng.normal(size=size), lower=True, trans=1)
        means[i], drawn[i] = here.mean, here.mean + np.sqrt(here.s2) * away
        within += here.s2 * inverse_of(here.low) / len(ws)
    return means.mean(axis=0), within + np.atleast_2d(np.cov(means.T, bias=True)), drawn


class StandIn:
    """A cubic in the numbers, fitted to logarithms of probabilities already computed."""

    def __init__(self, ws: NDArray, values: NDArray) -> None:
        good = values > values.max() - 30
        ws, values = ws[good], values[good]
        near = values > values.max() - 15
        self.centre, self.top = ws[near].mean(axis=0), float(values.max())
        self.root = np.linalg.cholesky(np.cov(ws[near].T))
        self.back = np.linalg.inv(self.root)
        k = ws.shape[1]
        self.pairs = np.triu_indices(k)
        self.triples = np.array(
            [(i, j) for i in range(k) for j in range(len(self.pairs[0])) if i <= self.pairs[0][j]]
        ).T
        z = (ws - self.centre) @ self.back.T
        self.reach = float(np.max(np.linalg.norm(z[near], axis=1)))
        share = np.exp(-0.5 * np.maximum(values.max() - values - 8, 0) / 4)
        a = self.terms(z)
        ridge = 1e-3 * np.eye(a.shape[1])
        self.c = np.linalg.solve(a.T @ (share[:, None] * a) + ridge, a.T @ (share * (values - self.top)))
        self.miss = float(np.std((a @ self.c - (values - self.top))[near]))

    def terms(self, z: NDArray) -> NDArray:
        two = z[:, self.pairs[0]] * z[:, self.pairs[1]]
        three = z[:, self.triples[0]] * two[:, self.triples[1]]
        return np.concatenate([np.ones((len(z), 1)), z, two, three], axis=1)

    def __call__(self, z: NDArray) -> NDArray:
        """At scaled numbers z; beyond the reach of the fit it falls off, so that it stays a probability."""
        r = np.linalg.norm(z, axis=1)
        inside = np.minimum(1.0, self.reach / np.maximum(r, 1e-9))
        cubic = self.terms(z * inside[:, None]) @ self.c
        return cubic / WIDER - 3 * np.maximum(r - self.reach, 0)


def with_stand_in(
    target: Callable[[NDArray], float],
    at: NDArray,
    stand_in: StandIn,
    rounds: int,
    rng: np.random.Generator,
    pool: ThreadPoolExecutor,
) -> tuple[NDArray, float]:
    """Chains (chain, round, number) of exp(target).

    Each round takes ``INNER`` Metropolis steps on the stand-in, which are reversible for it, and accepts
    their end with the ratio of true to stand-in there and at the start; then one plain step. This keeps
    exactly to the true probability, whatever the error of the stand-in.
    """
    k = at.shape[1]
    z = (at - stand_in.centre) @ stand_in.back.T
    true, cheap = np.array(list(pool.map(target, at))), stand_in(z)
    out, taken = np.empty((len(at), rounds, k)), 0
    for i in range(rounds):
        end, end_cheap = z.copy(), cheap.copy()
        for _ in range(INNER):
            # steps of several lengths: the spread differs from place to place
            length = 2.0 / np.sqrt(k) * 10 ** rng.uniform(-0.6, 0.2, size=(len(z), 1))
            trial = end + length * rng.normal(size=z.shape)
            v = stand_in(trial)
            ok = np.log(rng.uniform(size=len(z))) < v - end_cheap
            end[ok], end_cheap[ok] = trial[ok], v[ok]
        end_true = np.array(list(pool.map(target, stand_in.centre + end @ stand_in.root.T)))
        ok = np.log(rng.uniform(size=len(z))) < (end_true - end_cheap) - (true - cheap)
        z[ok], true[ok], cheap[ok] = end[ok], end_true[ok], end_cheap[ok]
        taken += int(ok.sum())
        # and a plain step, which leaves the places where the stand-in is poor
        trial = z + 2.0 / np.sqrt(k) * 10 ** rng.uniform(-0.8, 0.0, size=(len(z), 1)) * rng.normal(
            size=z.shape
        )
        trial_true = np.array(list(pool.map(target, stand_in.centre + trial @ stand_in.root.T)))
        ok = np.log(rng.uniform(size=len(z))) < trial_true - true
        z[ok], true[ok], cheap[ok] = trial[ok], trial_true[ok], stand_in(trial)[ok]
        out[:, i] = stand_in.centre + z @ stand_in.root.T
    return out, taken / (rounds * len(at))


def sampled(
    target: Callable[[NDArray], float], best: NDArray, bend: NDArray, pool: ThreadPoolExecutor
) -> tuple[NDArray, dict]:
    """Samples of the numbers: plain chains to fit the stand-in, rounds to fit it again, then the rest."""
    tried: list[tuple[NDArray, float]] = []

    def kept(w: NDArray) -> float:
        value = target(w)
        if np.isfinite(value):
            tried.append((w, value))
        return value

    def fitted() -> StandIn:
        return StandIn(np.array([w for w, _ in tried]), np.array([v for _, v in tried]))

    value, vector = np.linalg.eigh(bend)
    shape = np.linalg.cholesky((vector / np.maximum(value, 0.5)) @ vector.T)
    chains, _ = averaging.sample(kept, best, pool, shape=shape, steps=STEPS)
    rng = np.random.default_rng(13)
    chains, _ = with_stand_in(kept, chains[:, -1], fitted(), ROUNDS[0], rng, pool)
    stand_in = fitted()
    chains, share = with_stand_in(target, chains[:, -1], stand_in, ROUNDS[1], rng, pool)
    return chains, {
        "spread_of_chains": averaging.spread_of(chains),
        "ends_taken": share,
        "error_of_the_stand_in": stand_in.miss,
    }


def smooth_choice(seen: Seen, between: NDArray, pool: ThreadPoolExecutor) -> tuple[tuple, float]:
    """The model under ``together`` at its most probable numbers, and the summed probability."""
    data, fine = (averaging.reduced(seen, between, left_out) for left_out in averaging.LEFT_OUT)
    best = averaging.at_the_best(seen, between, TOGETHER, pool)[0]

    def value(w: NDArray) -> float:
        return averaging.log_probability(fine, TOGETHER, w)

    def slope(w: NDArray) -> NDArray:
        return np.array([(value(w + h) - value(w - h)) / 2e-3 for h in 1e-3 * np.eye(len(w))])

    log_norm = 3 * np.log(averaging.WIDE) + 1.5 * np.log(2 * np.pi)
    total = summed(value(best), curvature(slope, best), log_norm)
    return averaging.average(fine, TOGETHER, np.repeat(best[None], DRAWS, axis=0), pool), total


def solved(
    problem: inversion.Problem, grid: Grid, m: NDArray, log: Callable[[str], None]
) -> tuple[Seen, NDArray, NDArray, NDArray, dict]:
    """The data linear around the model of the most probable numbers; those numbers and their curvature."""
    w = START
    for turn in range(TURNS):
        waves = problem.scatterings(problem.cells(m))
        residual, j = problem.residual(waves), problem.jacobian(waves)
        seen = seen_from(j, j @ m.ravel() - residual)
        w, bend = most_probable(grid, seen, w)
        here = at(grid, seen, w)
        sd = np.sqrt(here.s2 * np.diag(inverse_of(here.low)))
        moved = float(np.sqrt(np.mean((here.mean - m.ravel()) ** 2 / sd**2)))
        numbers = dict(zip(NAMES, w.round(3).tolist(), strict=False))
        log(f"turn {turn + 1}: moved {moved:.3f} s.d., {numbers}")
        model = here.mean.reshape(-1, 3)
        if moved < SETTLED or problem.least_stiffness(problem.cells(model)) <= 0:
            break
        m = model
    return seen, j, w, bend, {"turns": turn + 1, "moved": moved}


def blob(x: NDArray, centre: tuple, axes: tuple) -> NDArray:
    rho = np.sqrt(np.sum(((x - np.array(centre)) / np.array(axes)) ** 2, axis=1))
    return 0.5 * (1 - np.tanh(3 * (rho - 1)))


def satellite(x: NDArray) -> NDArray:
    """A small piece away from the body, with two fifths of its contrast."""
    return 0.4 * blob(x, (0.3, -0.75, -0.55), (0.35, 0.35, 0.35))


def misfits(x: NDArray, truth: NDArray) -> dict[str, NDArray]:
    """Bodies at the nodes that an ellipsoid does not describe."""
    two = blob(x, (0, -0.65, 0), (0.6, 0.45, 0.8)) + blob(x, (0, 0.65, 0), (0.6, 0.45, 0.8))
    bent = np.maximum(blob(x, (-0.35, 0, 0), (0.4, 1.1, 0.5)), blob(x, (0.25, 0.7, 0), (0.7, 0.4, 0.5)))
    apart = blob(x, (0, 0.4, 0.3), (0.6, 0.6, 0.6)) + satellite(x)
    alike = {"two": two, "bent": bent, "satellite": apart}
    same = {k: np.repeat(v[:, None], 3, axis=1) for k, v in alike.items()}
    return same | {"unlike": unlike(x, truth[:, 0])}


def in_cells(mean: NDArray, covariance: NDArray, truth: NDArray, to_cells: NDArray) -> dict:
    """The test for the mean of each parameter over each cell, which is what the waves see.

    The fit to the grid leaves a zigzag between neighbouring nodes that the cells hardly hold."""
    means, n = to_cells[::4], len(truth)
    c, true = covariance.reshape(n, 3, n, 3), means @ truth
    e = means @ mean.reshape(n, 3) - true
    sd = np.sqrt([np.einsum("ci,ij,cj->c", means, c[:, a, :, a], means, optimize=True) for a in range(3)]).T
    body = np.max(np.abs(true), axis=1) > 0.1
    ratio = np.abs(e) / sd
    return {
        "cells": [int(body.sum()), int((~body).sum())],
        "rms_error": [float(np.sqrt(np.mean(e[i] ** 2))) for i in (body, ~body)],
        "rms_sd": [float(np.sqrt(np.mean(sd[i] ** 2))) for i in (body, ~body)],
        "in_the_body": [float(np.mean(ratio[body] < k)) for k in (1, 2)],
        "outside": [float(np.mean(ratio[~body] < k)) for k in (1, 2)],
    }


def nearest_outline(grid: Grid, truth: NDArray, to_cells: NDArray, start: NDArray) -> NDArray:
    """The outline of this form, times a number, nearest to ``truth`` (one value to a node) in the cells."""

    def shape(q: NDArray) -> NDArray:
        return q[7] * grid.fitted(outline(grid.points, np.r_[q[:7], start[7:SHAPE]]))

    fit = scipy.optimize.least_squares(
        lambda q: to_cells @ (shape(q) - truth), np.r_[start[:7], 1.0], x_scale=0.05
    )
    return shape(fit.x)


def misfit_of_form(grid: Grid, truth: NDArray, to_cells: NDArray, start: NDArray) -> dict:
    """How closely any outline of this form can follow ``truth``."""
    e, means = nearest_outline(grid, truth, to_cells, start) - truth, to_cells[::4]
    body, node = np.abs(means @ truth) > 0.1, np.abs(truth) > 0.1
    return {
        "nodes_in_the_body": float(np.sqrt(np.mean(e[node] ** 2))),
        "cells_in_the_body": float(np.sqrt(np.mean((means @ e)[body] ** 2))),
    }


def tested(
    grid: Grid,
    seen: Seen,
    truth: NDArray,
    gram: NDArray,
    size: float,
    best: NDArray,
    bend: NDArray,
    pool: ThreadPoolExecutor,
    part: NDArray | None = None,
) -> dict:
    """Everything after the turns, for one body."""
    body = np.max(np.abs(truth), axis=1) > 0.1
    chains, agreement = sampled(lambda w: log_probability(grid, seen, w), best, bend, pool)
    ws = chains.reshape(-1, chains.shape[-1])
    ws_used = ws[np.linspace(0, len(ws) - 1, DRAWS).round().astype(int)]
    mean = average(grid, seen, ws_used)
    to_cells = inversion.nodes_to_cells(*GRID[:2])
    log_norm = float(np.sum(np.log(SPREAD))) + 3 * np.log(averaging.WIDE) + 6 * np.log(2 * np.pi)
    own = summed(at(grid, seen, best).value, bend, log_norm)
    smooth, other = smooth_choice(seen, averaging.smoothness(*GRID[:2]), pool)
    ways = {
        "average": mean,
        "most_probable": average(grid, seen, np.repeat(best[None], DRAWS, axis=0)),
        "smooth": smooth,
    }
    extra = {}
    if part is not None:  # the mean change of mu over these nodes, and its standard deviation
        pick = np.zeros(truth.shape)
        pick[part, 1] = 1 / part.sum()
        pick = pick.ravel()
        extra = {
            "satellite": {"nodes": int(part.sum()), "truth": float(pick @ truth.ravel())}
            | {k: [float(pick @ v[0]), float(np.sqrt(pick @ v[1] @ pick))] for k, v in ways.items()}
        }
    return (
        agreement
        | extra
        | {
            "log_probability_over_smooth": float(own - other),
            "numbers": {
                name: np.percentile(ws[:, i], [2.5, 50, 97.5]).tolist() for i, name in enumerate(NAMES)
            },
            "nodes_in_the_body": int(body.sum()),
            **{k: averaging.judged(*v, truth, gram, body, size) for k, v in ways.items()},
            "in_cells": {k: in_cells(v[0], v[1], truth, to_cells) for k, v in ways.items()},
            "samples": np.round(ws_used, 4).tolist(),
            "model": np.round(mean[0].reshape(-1, 3), 4).tolist(),
            "sd": np.round(np.sqrt(np.diag(mean[1])).reshape(-1, 3), 4).tolist(),
            "truth_at_the_nodes": np.round(truth, 4).tolist(),
        }
    )


def made_up_body(seed: int) -> dict:
    """One body and its numbers, drawn from the description itself, on 27 nodes with 150 made-up data."""
    global ROUNDS, INNER
    averaging.WIDE, ROUNDS, INNER = 0.5, (100, 200), 50
    fixed = np.random.default_rng(41)
    j = 3 * fixed.normal(size=(150, 81)) * np.exp(-fixed.uniform(0, 4, size=81))
    rng, grid = np.random.default_rng([seed, 9]), grid_of(4, 4, 0.8)
    partial = np.r_[2 * rng.beta(1.5, 1.5, size=2) - 1, rng.uniform(-1, 1)]
    w = np.r_[MIDDLE + SPREAD * rng.normal(size=SHAPE), 0.5 * rng.normal(size=3), np.arctanh(partial)]
    low_k = np.linalg.cholesky(between_nodes(grid, w))
    m = low_k @ rng.normal(size=(27, 3)) @ np.linalg.cholesky(TOGETHER.covariance(w[SHAPE:])).T
    seen = seen_from(j, j @ m.ravel() + rng.normal(size=150))
    with ThreadPoolExecutor(1) as pool:
        best, bend = most_probable(grid, seen, w)
        chains, _ = sampled(lambda w: log_probability(grid, seen, w), best, bend, pool)
    ws = chains.reshape(-1, len(w))[:: chains.shape[0] * chains.shape[1] // 400]
    ways = {"average": average(grid, seen, ws), "most_probable": average(grid, seen, best[None])}
    body = np.arange(27) % 2 == 0
    out = {}
    for way, (mean, covariance, _) in ways.items():
        got = averaging.judged(mean, covariance, m.reshape(1, -1), m, np.eye(81), body, 1.0)
        shares = [0.5 * (a + b) for a, b in zip(got["in_the_body"], got["outside"], strict=True)]
        out[way] = [got["joint"], *shares]
    return out


def made_up() -> dict:
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        got = list(pool.map(made_up_body, range(MADE_UP)))
    out: dict = {"bodies": MADE_UP}
    for way in got[0]:
        v = np.array([g[way] for g in got])
        names = ("joint", "within_one", "within_two")
        error = v.std(axis=0, ddof=1) / np.sqrt(len(v))
        out[way] = {k: [float(a), float(b)] for k, a, b in zip(names, v.mean(axis=0), error, strict=True)}
    return out


def main() -> None:
    """All cases, or those named.

    The bodies that the outline does not describe use the moderate body's Jacobian: at the outline's model
    when that body is run too, else at the smooth one, which changes them a little.
    """
    start = time.perf_counter()
    cases = sys.argv[1:] or ["made_up", *inversion.BODIES, "two", "bent", "unlike", "satellite"]

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    def keep(name: str, got: dict) -> None:
        record = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps(record | {name: got}) + "\n")
        log(
            f"{name}: "
            + str(
                {k: v for k, v in got.items() if k not in ("model", "sd", "truth_at_the_nodes", "samples")}
            )
        )

    if "made_up" in cases:
        keep("made_up", made_up())
        cases.remove("made_up")
    if not cases:
        return
    found = json.loads(averaging.OUT.read_text())
    stored = json.loads(inversion.DATA.read_text())
    if stored["described"] != json.loads(json.dumps(inversion.described())):
        raise SystemExit(f"{inversion.DATA}: made with other settings; run measure_interface_inversion.py.")
    ops, rows = zip(*operators(), strict=True)
    log("operators")
    inversion.COARSE, inversion.WORKERS = GRID, 8
    grid = grid_of(*GRID)
    others = [c for c in cases if c not in inversion.BODIES]
    with ThreadPoolExecutor(averaging.CHAINS) as pool:
        for body in inversion.BODIES:
            if body not in cases and not (body == "moderate" and others):
                continue
            clean = [np.array(d) @ np.array([1.0, 1.0j]) for d in stored["data"][body]]
            problem = inversion.Problem(list(ops), list(rows), clean, np.array(inversion.BODIES[body]))
            norm = np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(problem.truth))[:, None]
            to_cells, true = problem.to_cells, problem.truth.reshape(-1, 3)
            truth = np.linalg.lstsq(np.sqrt(norm) * to_cells, np.sqrt(norm) * true, rcond=None)[0]
            gram = np.kron(to_cells.T @ (norm * to_cells), np.eye(3))
            m = np.array(found[body]["together"]["model"])
            if body in cases:
                seen, j, best, bend, turns = solved(problem, grid, m, log)
                size = float(np.sum(norm * true**2))
                got = turns | tested(grid, seen, truth, gram, size, best, bend, pool)
                got["misfit_of_form"] = misfit_of_form(grid, truth[:, 1], to_cells, best)
                last = problem.cells(np.array(got["model"]))
                residual = problem.residual(problem.scatterings(last))
                got["misfit_over_data"] = float(residual @ residual / problem.n_data)
                keep(body, got)
            else:
                j = problem.jacobian(problem.scatterings(problem.cells(m)))
            if body == "moderate":
                for name in others:
                    other = misfits(grid.nodes, truth)[name]
                    noise = np.random.default_rng(5).normal(size=len(j))
                    seen = seen_from(j, j @ other.ravel() + noise)
                    best, bend = most_probable(grid, seen, START)
                    size = float(other.ravel() @ gram @ other.ravel())
                    part = satellite(grid.nodes) > 0.1 if name == "satellite" else None
                    keep(name, tested(grid, seen, other, gram, size, best, bend, pool, part))
    log("done")


if __name__ == "__main__":
    main()
