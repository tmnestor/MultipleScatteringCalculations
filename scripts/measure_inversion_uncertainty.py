"""How uncertain is the body that the small inversion recovers, and are its error bars right?

THE STATEMENT. The data over their noise are d(m) + s n, n of unit variance; the differences D m between
neighbouring nodes are taken as random with variance s^2 / alpha before the data are seen. Then what the
data leave possible is, near the solution, a Gaussian around it with covariance s^2 H^-1, H the Hessian of

    1/2 |r(m)|^2 + 1/2 alpha |D m|^2,    H = J^T J + alpha D^T D + S,

S the residual r times the second derivative of the data. The factor s allows for noise that is larger than
stated; here that is the error of the inversion's own grid.

THE WEIGHT. A weight chosen by the misfit says nothing about how much a body varies. Here alpha and s are
those that make the data most probable. With the data linear in the model near the solution, that maximises

    - N/2 log O(alpha) + 1/2 log det(alpha D^T D) - 1/2 log det(J^T J + alpha D^T D),    s^2 = O / N,

N the number of data and O the least value of |r|^2 + alpha |D m|^2. The weight and the model depend on each
other: Gauss-Newton steps and this maximum follow in turn until neither changes.

THE FULL HESSIAN. H = L (1 + X) L^T with L L^T = J^T J + alpha D^T D and X = L^-1 S L^-T. Lanczos
iterations give the eigenvalues x and vectors q of X that differ most from zero, and

    H^-1 = (J^T J + alpha D^T D)^-1 - sum of x / (1 + x) u u^T,    u = L^-T q.

Each iteration takes two solves for each wave and frequency. The change is stored also for half as many
iterations, to show whether it has settled.

THE TEST. The true body is known here, and enters nowhere above. Compared are the root mean square error
that the covariance predicts, over the true body, with the actual one; and the share of nodes whose true
value lies within one and two standard deviations, which should be 68 and 95 %, over all nodes and over those
where the body has more than a tenth of its core's contrast. The true body at the nodes is the nodal model
nearest to it. ``joint`` is e C^-1 e over the number of unknowns, e the error and C the covariance: it tests
all combinations of nodes at once, those that the data see best included, and should be one.

Run:  PYTHONPATH=. OMP_NUM_THREADS=1 python -u scripts/measure_inversion_uncertainty.py [body ...]
Writes scripts/measure_inversion_uncertainty.json; reads the data and the models of
``measure_interface_inversion.py``.
"""

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion
from measure_inversion_hessian import full_hessian
from measure_inversion_jacobians import problems

OUT = Path(__file__).with_suffix(".json")
WEIGHTS = 10.0 ** np.arange(-2.0, 3.01, 0.05)
ROUNDS = 10  # of weight and step, at most
LANCZOS = 40
SOLVES_TO = 1e-4  # relative tolerance of the solves in the products with S


def evidence(j: NDArray, wanted: NDArray, smooth: NDArray, alphas: NDArray) -> tuple[NDArray, NDArray]:
    """The logarithm of the probability of data ``wanted`` = J m + noise, but for a constant, and s^2, for
    each alpha."""
    n_data, n = j.shape
    rough = smooth.T @ smooth
    w, v = scipy.linalg.eigh(j.T @ j, rough)  # V^T J^T J V = diag(w), V^T D^T D V = 1
    w = np.maximum(w, 0.0)
    b = v.T @ (j.T @ wanted)
    least = np.array([wanted @ wanted - np.sum(b**2 / (w + a)) for a in alphas])
    volume = np.array([0.5 * n * np.log(a) - 0.5 * np.sum(np.log(w + a)) for a in alphas])
    return -0.5 * n_data * np.log(least) + volume, least / n_data


def corrections(
    product: Callable[[NDArray], NDArray], normal: NDArray, steps: int, seed: int = 7
) -> list[tuple[NDArray, NDArray]]:
    """The eigenvalues x and the vectors u, as columns, of the correction to the inverse of ``normal``
    for the Hessian normal + S, ``product`` multiplying by S; after half the steps and after all."""
    low = scipy.linalg.cholesky(normal, lower=True)

    def times(q: NDArray) -> NDArray:
        inner = product(scipy.linalg.solve_triangular(low, q, lower=True, trans="T"))
        return scipy.linalg.solve_triangular(low, inner, lower=True)

    q = np.random.default_rng(seed).normal(size=len(normal))
    basis, diagonal, beside, out = [q / np.linalg.norm(q)], [], [], []
    for k in range(1, steps + 1):
        y = times(basis[-1])
        diagonal.append(basis[-1] @ y)
        if k in (steps // 2, steps):
            x, z = scipy.linalg.eigh_tridiagonal(diagonal, beside)
            vectors = np.array(basis).T @ z
            out.append((x, scipy.linalg.solve_triangular(low, vectors, lower=True, trans="T")))
        for _ in range(2):  # against every vector so far, twice, for rounding
            y = y - np.array(basis).T @ (np.array(basis) @ y)
        beside.append(np.linalg.norm(y))
        basis.append(y / beside[-1])
    return out


def settle(problem: inversion.Problem, m: NDArray) -> tuple[NDArray, NDArray, NDArray, float, float, list]:
    """The model and the most probable weight for it: m, the residual, J, alpha, s^2 and the way there."""
    waves = problem.scatterings(problem.cells(m))
    residual, j = problem.residual(waves), problem.jacobian(waves)
    trail: list[dict] = []
    for _ in range(ROUNDS):
        logs, scales = evidence(j, j @ m.ravel() - residual, problem.smooth, WEIGHTS)
        best = int(np.argmax(logs))
        alpha = float(WEIGHTS[best])

        def objective(m: NDArray, r: NDArray, a: float = alpha) -> float:
            return float(r @ r + a * np.sum((problem.smooth @ m.ravel()) ** 2))

        now = objective(m, residual)
        wanted, length = problem.step(j, j @ m.ravel() - residual, alpha), 1.0
        while length > 0.05:
            trial = m + length * (wanted - m)
            if problem.least_stiffness(problem.cells(trial)) > 0:
                waves = problem.scatterings(problem.cells(trial))
                new = problem.residual(waves)
                if objective(trial, new) <= now * (1 + 1e-9):
                    break
            length /= 2
        else:
            break  # at the solution for this weight, to the accuracy of the solves
        gain = 1 - objective(trial, new) / now
        entry = problem.entry(alpha, problem.cells(trial), new)
        entry = {k: v for k, v in entry.items() if k != "model"}
        trail.append(entry | {"noise_scale": float(np.sqrt(scales[best])), "length": length, "gain": gain})
        print("  ", trail[-1], flush=True)
        m, residual, j = trial, new, problem.jacobian(waves)
        if len(trail) > 1 and trail[-2]["alpha"] == alpha and gain < inversion.GAIN:
            break
    return m, residual, j, alpha, float(scales[best]), trail


def judged(problem: inversion.Problem, m: NDArray, truth: NDArray, covariance: NDArray) -> dict:
    """The covariance against the actual error of the model."""
    norm = np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(problem.truth))[:, None]
    gram = np.kron(problem.to_cells.T @ (norm * problem.to_cells), np.eye(3))
    size = float(np.sum(norm * problem.truth.reshape(-1, 3) ** 2))
    error, sd = m - truth, np.sqrt(np.diag(covariance)).reshape(-1, 3)
    body = truth[:, 0] > 0.1
    e = error.ravel()
    return {
        "predicted_error": float(np.sqrt(np.sum(gram * covariance) / size)),
        "actual_error": float(np.sqrt(e @ gram @ e / size)),
        "joint": float(e @ np.linalg.solve(covariance, e) / e.size),
        "within_one_and_two": [float(np.mean(np.abs(error) < k * sd)) for k in (1, 2)],
        "within_one_and_two_in_the_body": [float(np.mean((np.abs(error) < k * sd)[body])) for k in (1, 2)],
        "sd": np.round(sd, 5).tolist(),
    }


def measure(problem: inversion.Problem, found: dict) -> dict:
    way = found["ways"]["full"]
    to_cells = problem.to_cells

    def nodes(cells: NDArray, weight: NDArray | None = None) -> NDArray:
        w = np.ones((len(to_cells), 1)) if weight is None else weight
        return np.linalg.lstsq(w * to_cells, w * cells.reshape(-1, 3), rcond=None)[0]

    truth = nodes(problem.truth, np.sqrt(np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(problem.truth)))[:, None])
    rough = problem.smooth.T @ problem.smooth
    record: dict = {
        "alpha_of_the_true_body": float(truth.size / (truth.ravel() @ rough @ truth.ravel())),
        "truth_at_the_nodes": np.round(truth, 5).tolist(),
        "nodes_in_the_body": int(np.sum(truth[:, 0] > 0.1)),
    }

    # the weight chosen by the misfit, with the Hessian of Gauss-Newton and the noise as stated
    e = way["path"][way["chosen"]["discrepancy"]]
    m = nodes(np.array(e["model"]))
    j = problem.jacobian(problem.scatterings(problem.cells(m)))
    covariance = np.linalg.inv(j.T @ j + e["alpha"] * rough)
    record["by_the_misfit"] = {"alpha": e["alpha"]} | judged(problem, m, truth, covariance)

    # the most probable weight
    m = nodes(np.array(way["path"][way["chosen"]["least_model_error"]]["model"]))
    m, residual, j, alpha, s2, trail = settle(problem, m)
    normal = j.T @ j + alpha * rough
    inverse = np.linalg.inv(normal)
    record |= {
        "alpha": alpha,
        "noise_scale": float(np.sqrt(s2)),
        "misfit_over_data": float(residual @ residual / problem.n_data),
        "least_stiffness": problem.least_stiffness(problem.cells(m)),
        "well_determined": float(np.trace(inverse @ (j.T @ j))),
        "trail": trail,
        "at_the_nodes": np.round(m, 5).tolist(),
        "gauss_newton": judged(problem, m, truth, s2 * inverse),
    }
    print({k: v for k, v in record["gauss_newton"].items() if k != "sd"}, flush=True)

    # the full Hessian
    waves = problem.scatterings(problem.cells(m))
    for wave in (w for at in waves for w in at):
        wave.tol = SOLVES_TO
    whole, count = full_hessian(problem, waves), 0

    def second(v: NDArray) -> NDArray:
        nonlocal count
        count += 1
        if count % 10 == 0:
            print(f"   product {count}", flush=True)
        return whole(v) - j.T @ (j @ v)

    record["full"] = []
    for x, u in corrections(second, normal, LANCZOS):
        covariance = s2 * (inverse - (u * (x / (1 + x))) @ u.T)
        got = {"iterations": len(x), "curvature": [float(1 + x[0]), float(1 + x[-1])]}
        if x[0] > -1:  # else no minimum, and no covariance
            got |= judged(problem, m, truth, covariance)
            ratio = np.sqrt(np.diag(covariance) / np.diag(s2 * inverse))
            got["sd_over_gauss_newton"] = [float(ratio.min()), float(np.median(ratio)), float(ratio.max())]
        record["full"].append(got)
        print({k: v for k, v in got.items() if k != "sd"}, flush=True)
    return record


def main() -> None:
    start, bodies = time.perf_counter(), sys.argv[1:] or list(inversion.BODIES)
    for body, problem, found in problems():
        if body not in bodies:
            continue
        print(body, flush=True)
        measured = measure(problem, found)
        record = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps(record | {body: measured}) + "\n")
        print(f"[{time.perf_counter() - start:5.0f} s] {body} done", flush=True)


if __name__ == "__main__":
    main()
