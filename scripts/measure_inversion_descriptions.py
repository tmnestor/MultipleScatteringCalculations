"""Which description of a body gives the small inversion error bars that are right inside the body too?

``measure_inversion_uncertainty.py`` takes the differences between neighbouring nodes as random, equally
large everywhere. Its error bars have the right size on average and the wrong place, and its test of all
nodes at once fails. Here two things are changed: the grid, and the description of a body before the data
are seen.

THE GRID is that of ``measure_inversion_angles_frequencies.py``: 10 x 10 x 8 cells of 0.267 km, 1701
unknowns. The nodal model nearest to the true body then gives the data of the true body much more nearly.

THE DESCRIPTIONS. Before the data, the unknowns m (nodes, and lambda, mu, rho at each) are Gaussian with
the precision (A x P) / s^2, A between nodes and P between the three parameters:

- ``first``: A = alpha L, L = D^T D, with D the differences of neighbouring nodes, and P = 1;
- ``second``: A = alpha L^2. L m is the second difference of m, summed over the three directions, and now
  that is random: the body is smooth;
- ``second by place``: A = alpha G^-1 L^2 G^-1, G diagonal with a size g(x) > 0 for every node: how large
  the changes are depends on the place. log g is a sum of Gaussian bumps 0.8 km wide on a grid of 0.8 km;
- ``second together``: as ``second``, with any P: the three parameters may vary together;
- ``second by place together``: both.

THE CHOICE of everything in a description (alpha, g, P) and of the scale s of the noise is the data's:
they maximise the probability of the data, summed over all models,

    - N/2 log O + 1/2 log det R - 1/2 log det (J^T J + R),    R = A x P,

O the least |r|^2 + m R m. The bumps of log g have a Gaussian weight of standard deviation 1.5 to keep
them finite. The same number compares the descriptions with one another: a difference of 10 is odds of 20
000. This maximum and Gauss-Newton steps with the exact Jacobian take turns. The true body is not used.

THE TEST is that of ``measure_inversion_uncertainty.py``, for nodes in the body and outside it: the
covariance is s^2 (J^T J + R)^-1. The full Hessian is left out, for it changed the error bars hardly at
all there.

THE THREE PARAMETERS of the true bodies change in proportion, which favours ``together``. So the last part
repeats the choice and the test, in linear theory with the Jacobian found for each body, for a
body whose lambda grows on one side, whose mu falls on the other, and whose rho grows at the front.

Run:  PYTHONPATH=. OMP_NUM_THREADS=8 python -u scripts/measure_inversion_descriptions.py [body ...]
Writes scripts/measure_inversion_descriptions.json; reads the data of ``measure_interface_inversion.py``.
"""

import json
import multiprocessing
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion
from measure_inversion_angles_frequencies import GRID, operator

from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp

OUT = Path(__file__).with_suffix(".json")
BUMPS = 0.8  # km, their width and their distance
LOOSE, BUMP = 9.0, 1.5  # standard deviations of the weights on the logarithms
ROUNDS = 6  # of choice and step, at most
START = 10.0 ** np.arange(3.0, 0.99, -0.5)  # weights of the inversion that gives the first model


@dataclass
class Seen:
    """What the data, linear in the model near the solution, say: J^T J, J^T y, y^T y and their number."""

    normal: NDArray
    b: NDArray
    square: float
    count: int


@dataclass
class Description:
    between_nodes: Callable[[NDArray], NDArray]  # of the logarithms
    start: NDArray
    widths: NDArray
    together: bool


def between_parameters(p: NDArray) -> NDArray:
    """A positive 3 x 3 matrix from six numbers."""
    low = np.zeros((3, 3))
    low[np.tril_indices(3)] = p
    low[np.diag_indices(3)] = np.exp(np.diag(low))
    return low @ low.T


def nodes_of(across: int, deep: int, side: float) -> NDArray:
    """The inner nodes' places (z, x, y) in km."""
    index = np.array(list(np.ndindex(deep - 1, across - 1, across - 1)), dtype=float) + 1
    return index * side - side / 2 * np.array([deep, across, across])


def descriptions(across: int, deep: int, side: float) -> dict[str, Description]:
    d = inversion.differences(across, deep)
    first = d.T @ d
    second = first @ first
    steps = [np.arange(-k, k + 1e-9, BUMPS) for k in (0.8, 1.6, 1.6)]
    centres = np.array(np.meshgrid(*steps, indexing="ij")).reshape(3, -1).T
    apart = np.sum((nodes_of(across, deep, side)[:, None] - centres[None]) ** 2, axis=-1)
    bumps = np.exp(-0.5 * apart / BUMPS**2)
    bumps /= bumps.sum(axis=1, keepdims=True)

    def by_place(w: NDArray) -> NDArray:
        size = np.exp(bumps @ w[1:])
        return np.exp(w[0]) * second / np.outer(size, size)

    one, n = np.array([0.5]), len(centres)
    wide, many = np.array([LOOSE]), np.r_[LOOSE, np.full(n, BUMP)]
    return {
        "first": Description(lambda w: np.exp(w[0]) * first, one, wide, False),
        "second": Description(lambda w: np.exp(w[0]) * second, one, wide, False),
        "second by place": Description(by_place, np.r_[0.5, np.zeros(n)], many, False),
        "second together": Description(lambda w: np.exp(w[0]) * second, one, wide, True),
        "second by place together": Description(by_place, np.r_[0.5, np.zeros(n)], many, True),
    }


def evidence(seen: Seen, what: Description, w: NDArray) -> tuple[float, NDArray]:
    """The logarithm of the data's probability, but for a constant and the weights on w; its gradient."""
    k = len(what.start)
    a = what.between_nodes(w[:k])
    p = between_parameters(w[k:]) if what.together else np.eye(3)
    n = len(a)
    whole = scipy.linalg.cho_factor(seen.normal + np.kron(a, p))
    own = scipy.linalg.cho_factor(a)
    m = scipy.linalg.cho_solve(whole, seen.b)
    least = seen.square - seen.b @ m
    value = -0.5 * seen.count * np.log(least) + 3 * np.sum(np.log(np.diag(own[0])))
    value += 0.5 * n * np.linalg.slogdet(p)[1] - np.sum(np.log(np.diag(whole[0])))

    # d value = tr(F dA) and tr(H dP); the matrices A and P are smooth in w and cheap: central differences
    inverse = scipy.linalg.cho_solve(whole, np.eye(3 * n)).reshape(n, 3, n, 3)
    m, scale = m.reshape(n, 3), seen.count / least
    f = -0.5 * scale * m @ p @ m.T + 1.5 * scipy.linalg.cho_solve(own, np.eye(n))
    f -= 0.5 * np.einsum("iajb,ab->ij", inverse, p, optimize=True)
    gradient = np.empty(len(w))
    for i in range(k):
        h = 1e-4 * (np.arange(k) == i)
        change = what.between_nodes(w[:k] + h) - what.between_nodes(w[:k] - h)
        gradient[i] = np.sum(f * change) / 2e-4
    if what.together:
        g = -0.5 * scale * m.T @ a @ m + 0.5 * n * np.linalg.inv(p)
        g -= 0.5 * np.einsum("iajb,ij->ab", inverse, a, optimize=True)
        for i in range(6):
            h = 1e-4 * (np.arange(6) == i)
            change = between_parameters(w[k:] + h) - between_parameters(w[k:] - h)
            gradient[k + i] = np.sum(g * change) / 2e-4
    return float(value), gradient


def choose(seen: Seen, what: Description, w: NDArray | None = None) -> NDArray:
    """The logarithms that make the data most probable."""
    widths = np.r_[what.widths, np.full(6 * what.together, LOOSE)]
    if w is None:
        w = np.r_[what.start, np.zeros(6 * what.together)]

    def cost(w: NDArray) -> tuple[float, NDArray]:
        try:
            value, gradient = evidence(seen, what, w)
        except np.linalg.LinAlgError:  # a step too far of the line search
            return 1e30, np.zeros(len(w))
        return 0.5 * float(np.sum((w / widths) ** 2)) - value, w / widths**2 - gradient

    return minimize(cost, w, jac=True, method="L-BFGS-B", options={"maxiter": 100}).x


def precision(what: Description, w: NDArray) -> NDArray:
    k = len(what.start)
    return np.kron(what.between_nodes(w[:k]), between_parameters(w[k:]) if what.together else np.eye(3))


def seen_from(j: NDArray, wanted: NDArray) -> Seen:
    return Seen(j.T @ j, j.T @ wanted, float(wanted @ wanted), len(wanted))


def judged(
    seen: Seen, prior: NDArray, m: NDArray, truth: NDArray, gram: NDArray, body: NDArray, size: float
) -> dict:
    """The error bars of the model m against its actual error; ``body`` marks the nodes inside."""
    whole = seen.normal + prior
    least = seen.square - 2 * seen.b @ m.ravel() + m.ravel() @ whole @ m.ravel()
    s2 = least / seen.count
    covariance = s2 * np.linalg.inv(whole)
    e, sd = (m - truth).ravel(), np.sqrt(np.diag(covariance))
    inside = np.repeat(body, 3)
    ratio = np.abs(e) / sd
    return {
        "noise_scale": float(np.sqrt(s2)),
        "predicted_error": float(np.sqrt(np.sum(gram * covariance) / size)),
        "actual_error": float(np.sqrt(e @ gram @ e / size)),
        "joint": float(e @ whole @ e / s2 / e.size),
        "in_the_body": [float(np.mean(ratio[inside] < k)) for k in (1, 2)],
        "outside": [float(np.mean(ratio[~inside] < k)) for k in (1, 2)],
        "error_over_sd": [float(np.sqrt(np.mean(ratio[i] ** 2))) for i in (inside, ~inside)],
        "mean_sd": [float(np.mean(sd[i])) for i in (inside, ~inside)],
        "model": np.round(m, 4).tolist(),
        "sd": np.round(sd.reshape(-1, 3), 4).tolist(),
    }


def chosen(what: Description, w: NDArray) -> dict:
    """The description in plain numbers."""
    k = len(what.start)
    out: dict = {"alpha": float(np.exp(w[0]))}
    if what.together:
        c = np.linalg.inv(between_parameters(w[k:]))
        root = np.sqrt(np.diag(c))
        out |= {"correlations": (c / np.outer(root, root))[np.triu_indices(3, 1)].tolist()}
    return out


def solved(problem: inversion.Problem, what: Description, m: NDArray, name: str) -> dict:
    """The model and the description for one body, by turns of ``choose`` and Gauss-Newton steps from m."""
    waves = problem.scatterings(problem.cells(m))
    residual, j, w = problem.residual(waves), problem.jacobian(waves), None
    for turn in range(ROUNDS):
        seen = seen_from(j, j @ m.ravel() - residual)
        w = choose(seen, what, w)
        prior = precision(what, w)
        wanted = np.linalg.solve(seen.normal + prior, seen.b).reshape(-1, 3)
        now, length = residual @ residual + m.ravel() @ prior @ m.ravel(), 1.0
        while length > 0.05:
            trial = m + length * (wanted - m)
            if problem.least_stiffness(problem.cells(trial)) > 0:
                waves = problem.scatterings(problem.cells(trial))
                new = problem.residual(waves)
                then = new @ new + trial.ravel() @ prior @ trial.ravel()
                if then <= now * (1 + 1e-9):
                    break
            length /= 2
        else:
            break
        m, residual, j = trial, new, problem.jacobian(waves)
        print(f"   {name}, turn {turn + 1}: length {length}, gain {1 - then / now:.1e}", flush=True)
        if 1 - then / now < inversion.GAIN:
            break
    seen = seen_from(j, j @ m.ravel() - residual)
    out = {"turns": turn + 1, "evidence": evidence(seen, what, w)[0]} | chosen(what, w)
    out |= {
        "misfit_over_data": float(residual @ residual / problem.n_data),
        "least_stiffness": problem.least_stiffness(problem.cells(m)),
    }
    return out | {"m": m, "j": j, "seen": seen, "prior": prior}


def unlike(nodes: NDArray, body: NDArray) -> NDArray:
    """A body of the same outline whose three parameters do not change together, at the nodes."""
    z, x, y = nodes.T

    def side(u: NDArray) -> NDArray:
        return 1 / (1 + np.exp(-u / 0.2))

    return np.stack([body * side(-x), -0.7 * body * side(x), 0.7 * body * side(y)], axis=1)


def measure(problem: inversion.Problem, j0: NDArray, log: Callable[[str], None]) -> tuple[dict, NDArray]:
    norm = np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(problem.truth))[:, None]
    cells = problem.to_cells
    true = problem.truth.reshape(-1, 3)
    truth = np.linalg.lstsq(np.sqrt(norm) * cells, np.sqrt(norm) * true, rcond=None)[0]
    gram = np.kron(cells.T @ (norm * cells), np.eye(3))
    size, body = float(np.sum(norm * true**2)), truth[:, 0] > 0.1

    def misfit(model: NDArray) -> dict:
        e = problem.entry(0.0, model, problem.residual(problem.scatterings(model)))
        return {k: e[k] for k in ("misfit_over_data", "model_error")}

    record: dict = {
        "misfit_of_the_truth": misfit(problem.truth)["misfit_over_data"],
        "nearest_nodal_model": misfit(problem.cells(truth)),
        "nodes_in_the_body": int(body.sum()),
        "truth_at_the_nodes": np.round(truth, 4).tolist(),
        "descriptions": {},
    }
    log(f"misfit of the truth {record['misfit_of_the_truth']:.3f}, nearest {record['nearest_nodal_model']}")
    path = inversion.invert(problem, False, j0)
    m = np.linalg.lstsq(cells, np.array(path[-1]["model"]).reshape(-1, 3), rcond=None)[0]
    j = j0
    for name, what in descriptions(*GRID).items():
        got = solved(problem, what, m, name)
        m, j = got.pop("m"), got.pop("j")
        got |= judged(got.pop("seen"), got.pop("prior"), m, truth, gram, body, size)
        record["descriptions"][name] = got
        log(f"{name}: " + str({k: v for k, v in got.items() if k not in ("model", "sd")}))

    # the three parameters not in proportion, in linear theory
    other = unlike(nodes_of(*GRID), truth[:, 0])
    other_size = float(other.ravel() @ gram @ other.ravel())
    wanted = j @ other.ravel() + np.random.default_rng(5).normal(size=len(j))
    seen, record["unlike"] = seen_from(j, wanted), {}
    for name in ("second", "second together"):
        what = descriptions(*GRID)[name]
        w = choose(seen, what)
        prior = precision(what, w)
        m = np.linalg.solve(seen.normal + prior, seen.b).reshape(-1, 3)
        got = {"evidence": evidence(seen, what, w)[0]} | chosen(what, w)
        got |= judged(seen, prior, m, other, gram, body, other_size)
        record["unlike"][name] = {k: v for k, v in got.items() if k not in ("model", "sd")}
        log(f"unlike, {name}: {record['unlike'][name]}")
    return record, j


def operators() -> list[tuple[iso.LateralOperator, NDArray]]:
    """The coupling and the map to the receivers on the finer grid, at each frequency."""
    couplings = iso.InterfaceCouplings(
        inversion.grid_of(*GRID[:2]),
        window=isp.Window(0.25),
        radius=8.0,
        depth_radius=4.0,
        split=True,
        workers=8,
    )
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        return [f.result() for f in [pool.submit(operator, couplings, o) for o in inversion.OMEGAS]]


def main() -> None:
    start, bodies = time.perf_counter(), sys.argv[1:] or list(inversion.BODIES)

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    ops, rows = zip(*operators(), strict=True)
    log("operators")
    inversion.COARSE, inversion.ALPHAS, inversion.WORKERS = GRID, START, 8
    stored = json.loads(inversion.DATA.read_text())
    if stored["described"] != json.loads(json.dumps(inversion.described())):
        raise SystemExit(f"{inversion.DATA}: made with other settings; run measure_interface_inversion.py.")
    for body in bodies:
        log(body)
        clean = [np.array(d) @ np.array([1.0, 1.0j]) for d in stored["data"][body]]
        problem = inversion.Problem(list(ops), list(rows), clean, np.array(inversion.BODIES[body]))
        j0 = problem.jacobian(problem.scatterings(np.zeros_like(problem.truth)))
        measured, _ = measure(problem, j0, log)
        record = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps(record | {body: measured}) + "\n")
    log("done")


if __name__ == "__main__":
    main()
