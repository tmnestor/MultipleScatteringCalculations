"""Does the full Hessian improve the small inversion?

The inversion with the exact Jacobian in ``measure_interface_inversion.py`` takes Gauss-Newton steps. Half
its objective has the Hessian J^T J + alpha D^T D + S, with S the residual over the noise times the second
derivative of the data, and Gauss-Newton leaves S out. Here every step is a Newton step with the whole of
it. All else is unchanged: the data, the weights alpha, the line search, the guard that keeps a solid, and
the rule that ends the steps at each alpha.

THE STEP solves (J^T J + alpha D^T D + S) p = -gradient by conjugate gradients, with the Hessian of
Gauss-Newton as the preconditioner, so that the first iteration goes along the Gauss-Newton step. Each
iteration costs one product with the full Hessian (``LinearisedScattering.hessian``): two solves for each
wave and frequency. It ends when the residual has fallen to a hundredth, or where the curvature is not
positive; the step is then the one so far, or that of Gauss-Newton if there is none.

WHAT IS STORED, for each alpha: the objective, the misfit, the error of the model and the solves, beside
those of the Gauss-Newton way; for each step the number of products, and the extremes of the ratio p H p /
p G p, H the full Hessian and G that of Gauss-Newton, over the directions p of the conjugate gradients. It
would be one without S. The weights stop at that of least model error, 10 for two bodies and 3.16 for the
strong one.

Run:  PYTHONPATH=. OMP_NUM_THREADS=1 python -u scripts/measure_inversion_hessian.py [body ...]
Writes scripts/measure_inversion_hessian.json; reads the data and the models of
``measure_interface_inversion.py``.
"""

import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion
from measure_inversion_jacobians import problems

OUT = Path(__file__).with_suffix(".json")
TOL = 1e-2  # of the conjugate gradients
MOST = 12  # products in one step


def newton_step(
    gradient: NDArray, hessian: Callable[[NDArray], NDArray], normal: NDArray
) -> tuple[NDArray, list[float], bool]:
    """The step p with hessian(p) = -gradient, by conjugate gradients preconditioned with ``normal``.

    Returns it, the ratio of the full to the Gauss-Newton curvature along each direction, and whether a
    direction without positive curvature ended the iteration."""
    factor = scipy.linalg.cho_factor(normal)
    p, r = np.zeros_like(gradient), -gradient
    z = scipy.linalg.cho_solve(factor, r)
    direction, rz = z, r @ z
    first, ratios = rz, []
    for _ in range(MOST):
        h = hessian(direction)
        curvature = direction @ h
        ratios.append(float(curvature / (direction @ normal @ direction)))
        if curvature <= 0:
            return (p if p.any() else direction), ratios, True
        length = rz / curvature
        p, r = p + length * direction, r - length * h
        z = scipy.linalg.cho_solve(factor, r)
        rz, before = r @ z, rz
        if rz <= TOL**2 * first:
            break
        direction = z + rz / before * direction
    return p, ratios, False


def full_hessian(problem: inversion.Problem, waves: list[list]) -> Callable[[NDArray], NDArray]:
    """The Hessian of half the misfit, over the noise, for changes of the nodes' values."""
    each = [
        (2 / s**2, wave, o)
        for at, observed, s in zip(waves, problem.observed, problem.sigma, strict=True)
        for wave, o in zip(at, observed, strict=True)
    ]
    pool = ThreadPoolExecutor(inversion.WORKERS)
    problem.solves += len(each)  # the adjoint field of each residual
    products = list(pool.map(lambda x: x[1].hessian(x[2]), each))

    def times(v: NDArray) -> NDArray:
        problem.solves += 2 * len(each)
        change = problem.cells(v.reshape(-1, 3)) * problem.core
        got = pool.map(lambda x: x[0][0] * x[1](change), zip(each, products, strict=True))
        total = sum(got, np.zeros_like(change)) * problem.core
        return (problem.to_cells.T @ total.reshape(-1, 3)).ravel()

    return times


def invert(problem: inversion.Problem, last: float) -> list[dict]:
    """As ``measure_interface_inversion.invert`` with the exact Jacobian, but by Newton steps; down to the
    weight ``last``."""
    m = np.zeros((problem.to_cells.shape[1], 3))
    waves = problem.scatterings(problem.cells(m))
    residual = problem.residual(waves)
    square = problem.smooth.T @ problem.smooth
    out = []

    def objective(m: NDArray, residual: NDArray, alpha: float) -> float:
        return float(residual @ residual + alpha * m.ravel() @ square @ m.ravel())

    for alpha in inversion.ALPHAS[inversion.ALPHAS > 0.99 * last]:
        inner = []
        for _ in range(inversion.STEPS):
            j = problem.jacobian(waves)
            data_part = full_hessian(problem, waves)
            p, ratios, stopped = newton_step(
                j.T @ residual + alpha * square @ m.ravel(),
                lambda v, a=alpha, h=data_part: h(v) + a * square @ v,
                j.T @ j + alpha * square,
            )
            inner.append(
                {"products": len(ratios), "ratios": [min(ratios), max(ratios)], "stopped": stopped}
            )
            now, length = objective(m, residual, alpha), 1.0
            while length > 0.1:
                trial = m + length * p.reshape(-1, 3)
                if problem.least_stiffness(problem.cells(trial)) <= 0:  # no solid
                    length /= 2
                    continue
                waves_t = problem.scatterings(problem.cells(trial))
                residual_t = problem.residual(waves_t)
                if objective(trial, residual_t, alpha) <= now * (1 + 1e-9):
                    break
                length /= 2
            else:
                break
            gain = 1 - objective(trial, residual_t, alpha) / now
            m, waves, residual = trial, waves_t, residual_t
            if gain < inversion.GAIN:
                break
        entry = problem.entry(alpha, problem.cells(m), residual)
        entry |= {
            "objective": objective(m, residual, alpha),
            "solves_so_far": problem.solves,
            "steps": inner,
        }
        out.append(entry)
        print({k: v for k, v in entry.items() if k != "model"}, flush=True)
    return out


def main() -> None:
    start, bodies = time.perf_counter(), sys.argv[1:] or list(inversion.BODIES)
    for body, problem, found in problems():
        if body not in bodies:
            continue
        way = found["ways"]["full"]
        last = way["path"][way["chosen"]["least_model_error"]]["alpha"]
        path = invert(problem, last)
        for e, g in zip(path, way["path"], strict=False):
            assert e["alpha"] == g["alpha"]
            keep = ("misfit_over_data", "model_error", "solves_so_far")
            e["gauss_newton"] = {k: g[k] for k in keep} | {"steps": g["steps"]}
            if "model" in g:
                # the model stored to five decimals, back at the nodes for its objective
                cells = np.array(g["model"])
                m = np.linalg.lstsq(problem.to_cells, cells.reshape(-1, 3), rcond=None)[0].ravel()
                rough = float(np.sum((problem.smooth @ m) ** 2))
                e["gauss_newton"]["objective"] = g["misfit_over_data"] * problem.n_data + e["alpha"] * rough
                norm = np.array([1.0, 1 / 3, 1 / 3, 1 / 3])[:, None]
                apart = np.sum(norm * (np.array(e["model"]) - cells) ** 2) / np.sum(norm * problem.truth**2)
                e["models_apart_over_truth"] = float(np.sqrt(apart))
            del e["model"]
        record = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps(record | {body: path}, indent=1) + "\n")
        print(f"[{time.perf_counter() - start:5.0f} s] {body} done", flush=True)


if __name__ == "__main__":
    main()
