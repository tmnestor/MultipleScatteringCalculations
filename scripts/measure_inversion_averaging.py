"""Error bars averaged over the numbers of a description, in place of taken at the most probable ones.

``measure_inversion_descriptions.py`` lets the data choose the numbers of a description of a body, and
then treats them as known. With the three parameters free to vary together, the ratio of their changes is
then known too well, and the test of all nodes at once fails. Here the numbers are uncertain too.

THE DESCRIPTIONS are two of that script's, on its grid (10 x 10 x 8 cells of 0.267 km, 1701 unknowns),
with the precision (L^2 x S^-1) / s^2, L = D^T D between the nodes and S a 3 x 3 covariance between the
changes of lambda, mu and rho:

- ``smooth``: S = exp(2 w) times the identity, one number;
- ``together``: S = diag(d) R diag(d), three sizes d = exp(w) and a correlation matrix R, six numbers.

BEFORE THE DATA each w is Gaussian with mean 0 and standard deviation 3, and every correlation matrix R is
equally probable. R is built from three partial correlations tanh(y), which take any value independently;
the weight (1 - t_1^2)^(1/2) (1 - t_2^2)^(1/2) on t = tanh(y), times dt/dy, makes R uniform.

THE SAMPLES. The probability of the numbers given the data is, but for a constant, that weight times

    O^(-N/2) det(S)^(-n/2) det(J^T J + L^2 x S^-1)^(-1/2),

O the least |r|^2 + m (L^2 x S^-1) m, with the noise's scale integrated out. It is computed in the few
hundred directions that the data see (``Reduced``), where S is not inverted. Eight chains of random steps
(Metropolis) sample it. They start at the greatest probability, spread out; the steps take the shape of
the samples so far during the first part, which is thrown away. ``spread_of_chains`` (Gelman and Rubin's
R) compares the chains with one another and should be near 1.

THE AVERAGE. For each sample the model is Gaussian with its own mean and covariance. Its scale s is
uncertain too: the covariance has the mean of s^2, O / (N - 2). The mean of the average is that of the
means; its covariance the mean of the covariances plus the covariance of the means.
The data are linear around the model of the most probable numbers, found by turns of the solver with the
exact Jacobian and of the choice of the numbers; the sampling comes after.

THE TEST is that of ``measure_inversion_descriptions.py``, for the average and for the most probable
numbers. In addition, the ratio of the mean changes of mu and of rho in the body to that of lambda, with
the standard deviation that each way gives it.

The last part is also as there: a body whose parameters do not change in proportion, in linear theory.

``made_up`` in place of a body tests the method itself on many small problems drawn from ``together``.

Run:  PYTHONPATH=. OMP_NUM_THREADS=1 python -u scripts/measure_inversion_averaging.py [body ...]
Writes scripts/measure_inversion_averaging.json; reads the data of ``measure_interface_inversion.py`` and
the models of ``measure_inversion_descriptions.py``.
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
from measure_inversion_angles_frequencies import GRID
from measure_inversion_descriptions import OUT as DESCRIPTIONS
from measure_inversion_descriptions import Seen, nodes_of, operators, seen_from, unlike

OUT = Path(__file__).with_suffix(".json")
WIDE = 3.0  # standard deviation of the logarithms of the sizes before the data
CHAINS = 8
STEPS = {1: (200, 200), 6: (1000, 2000)}  # of each chain, thrown away and kept, by the size of w
MADE_UP = 1400  # bodies
DRAWS = 200  # of the samples kept, for the average
TURNS = 3  # of sampling and linearisation, at most
LEFT_OUT = 1e-2, 1e-4  # sum of the eigenvalues of the directions left out, for the samples and the average
SETTLED = 0.1  # the mean moves by less than this many standard deviations (root mean square)


@dataclass
class Family:
    """A description with uncertain numbers w: the covariance S, and the logarithm of the weight on w."""

    size: int

    def covariance(self, w: NDArray) -> NDArray:
        if self.size == 1:
            return np.exp(2 * w[0]) * np.eye(3)
        a, b, c = np.tanh(w[3:])
        p, q, r = 1 / np.cosh(w[3:])  # sqrt(1 - t^2), without cancellation
        low = np.array([[1.0, 0.0, 0.0], [a, p, 0.0], [b, c * q, q * r]])
        low = np.exp(w[:3])[:, None] * low
        return low @ low.T

    def weight(self, w: NDArray) -> float:
        sizes = w if self.size == 1 else w[:3]
        value = -0.5 * float(np.sum((sizes / WIDE) ** 2))
        if self.size > 1:
            value -= float(np.sum(np.array([3.0, 3.0, 2.0]) * np.log(np.cosh(w[3:]))))
        return value


FAMILIES = {"smooth": Family(1), "together": Family(6)}


def smoothness(across: int, deep: int) -> NDArray:
    """L = D^T D between the nodes; the descriptions have the precision L^2."""
    d = inversion.differences(across, deep)
    return d.T @ d


PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@dataclass
class Reduced:
    """The data in the directions that they see, for a given smoothness between the nodes.

    With u = (L x 1) m the description is 1 x S, and the Jacobian J (L^-1 x 1) = U B^T + what is left out, U
    orthonormal. So all that depends on S is K = B^T (1 x S) B = sum_ab S_ab K_ab, a small matrix.
    """

    b: NDArray  # (node, parameter, direction)
    blocks: NDArray  # K_ab + K_ba for the PAIRS, or K_aa, the lower triangle, (pair, entry)
    places: NDArray  # of those entries in a matrix stored by columns
    c: NDArray  # U^T y
    rest: float  # |y|^2 - |c|^2
    count: int
    back: NDArray  # L^-1


def reduced(seen: Seen, between: NDArray, left_out: float) -> Reduced:
    back = np.linalg.inv(between)
    n = len(back)
    g = np.einsum("ij,jakb->iakb", back, seen.normal.reshape(n, 3, n, 3), optimize=True)
    g = np.einsum("iakb,kl->ialb", g, back, optimize=True).reshape(3 * n, 3 * n)
    value, vector = np.linalg.eigh((g + g.T) / 2)
    keep = (np.cumsum(np.maximum(value, 0)) > left_out) & (value > 0)
    b = (vector[:, keep] * np.sqrt(value[keep])).reshape(n, 3, -1)
    row, column = np.tril_indices(b.shape[2])
    blocks = np.empty((len(PAIRS), len(row)))
    for i, (one, two) in enumerate(PAIRS):
        k = b[:, one].T @ b[:, two]
        blocks[i] = (k if one == two else k + k.T)[row, column]
    y = (back @ seen.b.reshape(n, 3)).ravel()
    c = vector[:, keep].T @ y / np.sqrt(value[keep])
    return Reduced(b, blocks, row + column * b.shape[2], c, float(seen.square - c @ c), seen.count, back)


def small(data: Reduced, s: NDArray) -> NDArray:
    """The triangular factor of 1 + K."""
    n = len(data.c)
    k = np.zeros(n * n)
    k[data.places] = np.array([s[pair] for pair in PAIRS]) @ data.blocks
    k[:: n + 1] += 1
    low, info = scipy.linalg.lapack.dpotrf(k.reshape(n, n, order="F"), lower=1, clean=0, overwrite_a=1)
    if info:
        raise np.linalg.LinAlgError("not positive definite")
    return low


def log_probability(data: Reduced, family: Family, w: NDArray) -> float:
    """Of the numbers w given the data, but for a constant."""
    if np.max(np.abs(w)) > 30:
        return -np.inf
    try:
        low = small(data, family.covariance(w))
    except np.linalg.LinAlgError:
        return -np.inf
    half = scipy.linalg.solve_triangular(low, data.c, lower=True, check_finite=False)
    least = data.rest + half @ half
    value = -0.5 * data.count * np.log(least) - np.sum(np.log(np.diag(low)))
    return float(value + family.weight(w))


def most_probable(target: Callable[[NDArray], float], start: NDArray, pool: ThreadPoolExecutor) -> NDArray:
    """The greatest probability; differences for the gradient, in parallel."""
    k = len(start)

    def cost(w: NDArray) -> tuple[float, NDArray]:
        points = [w] + [w + sign * 1e-4 * row for row in np.eye(k) for sign in (1, -1)]
        v = np.array(list(pool.map(target, points)))
        if not np.all(np.isfinite(v)):
            return 1e30, np.zeros(k)
        return -v[0], -(v[1::2] - v[2::2]) / 2e-4

    return minimize(cost, start, jac=True, method="L-BFGS-B", options={"maxiter": 200}).x


def spread_of(chains: NDArray) -> float:
    """Gelman and Rubin's R of the halves of the chains, the largest over the numbers."""
    half = chains.shape[1] // 2
    halves = np.concatenate([chains[:, :half], chains[:, half : 2 * half]])
    within = np.mean(np.var(halves, axis=1, ddof=1), axis=0)
    between = np.var(np.mean(halves, axis=1), axis=0, ddof=1)
    return float(np.max(np.sqrt(1 + between / within)))


def sample(
    target: Callable[[NDArray], float],
    start: NDArray,
    pool: ThreadPoolExecutor,
    seed: int = 11,
    shape: NDArray | None = None,
    steps: tuple[int, int] | None = None,
) -> tuple[NDArray, dict]:
    """Samples (chain, step, number) of exp(target), and how well the chains agree.

    ``shape`` is the triangular factor of the covariance of the first steps, where it is known.
    """
    k = len(start)
    first, kept = steps or STEPS[k]
    rngs = [np.random.default_rng([seed, c]) for c in range(CHAINS)]
    spread, scale = (0.3 * np.eye(k) if shape is None else shape), 2.4 / np.sqrt(k)
    at = [start + spread @ rng.normal(size=k) for rng in rngs]
    shape = 0.1 * np.eye(k) if shape is None else shape
    value = list(pool.map(target, at))

    def run(c: int, steps: int) -> tuple[NDArray, int]:
        rng, out, taken = rngs[c], np.empty((steps, k)), 0
        for i in range(steps):
            trial = at[c] + scale * shape @ rng.normal(size=k)
            v = target(trial)
            if np.log(rng.uniform()) < v - value[c]:
                at[c], value[c], taken = trial, v, taken + 1
            out[i] = at[c]
        return out, taken

    done, block = 0, 50
    while done < first:
        got = list(pool.map(run, range(CHAINS), [block] * CHAINS))
        # the shape of the samples of the latter half of this block, of all chains
        late = np.concatenate([g[0][block // 2 :] for g in got])
        seen_so_far = np.atleast_2d(np.cov(late.T)) + 1e-8 * np.eye(k)
        shape = np.linalg.cholesky(seen_so_far)
        share = sum(g[1] for g in got) / (block * CHAINS)
        scale *= float(np.exp(np.clip(2 * (share - 0.25), -0.7, 0.7)))
        done, block = done + block, min(2 * block, 400)
    got = list(pool.map(run, range(CHAINS), [kept] * CHAINS))
    chains = np.array([g[0] for g in got])
    return chains, {
        "spread_of_chains": spread_of(chains),
        "steps_taken": sum(g[1] for g in got) / (kept * CHAINS),
    }


def average(
    data: Reduced, family: Family, ws: NDArray, pool: ThreadPoolExecutor, seed: int = 12
) -> tuple[NDArray, NDArray, NDArray]:
    """Mean and covariance of the model averaged over the samples ws, and one model drawn for each."""
    n, _, k = data.b.shape
    rngs = [np.random.default_rng([seed, i]) for i in range(len(ws))]
    means, drawn = np.empty((len(ws), 3 * n)), np.empty((len(ws), 3 * n))
    prior, seen = np.zeros((3, 3)), np.zeros((3 * n, 3 * n))

    def one(i: int) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        s = family.covariance(ws[i])
        low = small(data, s)
        spread = np.einsum("ab,ibk->iak", s, data.b, optimize=True)
        gain = np.einsum("ij,jak->iak", data.back, spread, optimize=True).reshape(3 * n, k)
        inner = scipy.linalg.cho_solve((low, True), data.c)
        s2 = (data.rest + data.c @ inner) / (data.count - 2)  # the mean of s^2 given w
        root = scipy.linalg.solve_triangular(low, gain.T, lower=True, check_finite=False)
        # a draw: one from the description, corrected by what the data say of it
        value, vector = np.linalg.eigh(s)
        u = rngs[i].normal(size=(n, 3)) @ (vector * np.sqrt(np.maximum(value, 0))).T
        d = np.einsum("iak,ia->k", data.b, u) + rngs[i].normal(size=k)
        x = (data.back @ u).ravel() - gain @ scipy.linalg.cho_solve((low, True), d)
        m = gain @ inner
        return m, s2 * s, np.sqrt(s2) * root, m + np.sqrt(s2) * x

    for start in range(0, len(ws), CHAINS):  # a few at a time, for the memory
        part = range(start, min(start + CHAINS, len(ws)))
        for i, (m, s, root, x) in zip(part, pool.map(one, part), strict=True):
            means[i], drawn[i] = m, x
            prior += s / len(ws)
            seen += root.T @ root / len(ws)
    within = np.kron(data.back @ data.back, prior) - seen
    return means.mean(axis=0), within + np.atleast_2d(np.cov(means.T, bias=True)), drawn


def judged(
    m: NDArray,
    covariance: NDArray,
    drawn: NDArray,
    truth: NDArray,
    gram: NDArray,
    body: NDArray,
    size: float,
) -> dict:
    """A model with its covariance against the true body; ``body`` marks the nodes inside."""
    e, sd = m - truth.ravel(), np.sqrt(np.diag(covariance))
    inside, ratio = np.repeat(body, 3), np.abs(e) / sd
    mean_change = drawn.reshape(len(drawn), -1, 3)[:, body].mean(axis=1)
    true_change = truth[body].mean(axis=0)
    ratios = mean_change[:, 1:] / mean_change[:, :1]
    return {
        "predicted_error": float(np.sqrt(np.sum(gram * covariance) / size)),
        "actual_error": float(np.sqrt(e @ gram @ e / size)),
        "joint": float(e @ np.linalg.solve(covariance, e) / e.size),
        "in_the_body": [float(np.mean(ratio[inside] < k)) for k in (1, 2)],
        "outside": [float(np.mean(ratio[~inside] < k)) for k in (1, 2)],
        "error_over_sd": [float(np.sqrt(np.mean(ratio[i] ** 2))) for i in (inside, ~inside)],
        "mean_sd": [float(np.mean(sd[i])) for i in (inside, ~inside)],
        "ratios_to_lambda": ratios.mean(axis=0).tolist(),
        "sd_of_the_ratios": ratios.std(axis=0).tolist(),
        "true_ratios": (true_change[1:] / true_change[0]).tolist(),
    }


def numbers(family: Family, ws: NDArray) -> dict:
    """Median and the middle 95 % of the sizes, and of one minus each correlation."""
    s = np.array([family.covariance(w) for w in ws])
    root = np.sqrt(np.einsum("kii->ki", s))
    out = {"sizes": np.percentile(root, [2.5, 50, 97.5], axis=0).T.tolist()}
    if family.size > 1:
        less = [1 - s[:, i, j] / root[:, i] / root[:, j] for i, j in ((0, 1), (0, 2), (1, 2))]
        out["one_less_correlation"] = np.percentile(less, [2.5, 50, 97.5], axis=1).T.tolist()
    return out


@dataclass
class Both:
    """The average and the most probable numbers' model, each (mean, covariance, models drawn)."""

    average: tuple[NDArray, NDArray, NDArray]
    at_the_most_probable: tuple[NDArray, NDArray, NDArray]
    best: NDArray
    record: dict


def at_the_best(
    seen: Seen, between: NDArray, family: Family, pool: ThreadPoolExecutor, start: NDArray | None = None
) -> tuple[NDArray, NDArray, NDArray]:
    """The most probable numbers, and the mean and the standard deviations of the model there."""
    data, fine = (reduced(seen, between, left_out) for left_out in LEFT_OUT)
    if start is None:
        start = np.zeros(family.size)
        start[3:] = 0.5
    best = most_probable(lambda w: log_probability(data, family, w), start, pool)
    mean, covariance, _ = average(fine, family, best[None], pool)
    return best, mean, np.sqrt(np.diag(covariance))


def averaged(
    seen: Seen, between: NDArray, family: Family, pool: ThreadPoolExecutor, best: NDArray | None = None
) -> Both:
    data, fine = (reduced(seen, between, left_out) for left_out in LEFT_OUT)
    if best is None:
        best = at_the_best(seen, between, family, pool)[0]

    def target(w: NDArray) -> float:
        return log_probability(data, family, w)

    chains, agreement = sample(target, best, pool)
    ws = chains.reshape(-1, family.size)
    ws = ws[np.linspace(0, len(ws) - 1, DRAWS).round().astype(int)]
    return Both(
        average(fine, family, ws, pool),
        average(fine, family, np.repeat(best[None], DRAWS, axis=0), pool),
        best,
        agreement | numbers(family, chains[:, ::10].reshape(-1, family.size)),
    )


def measure(
    problem: inversion.Problem,
    models: dict[str, NDArray],
    pool: ThreadPoolExecutor,
    log: Callable[[str], None],
) -> dict:
    norm = np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(problem.truth))[:, None]
    cells = problem.to_cells
    true = problem.truth.reshape(-1, 3)
    truth = np.linalg.lstsq(np.sqrt(norm) * cells, np.sqrt(norm) * true, rcond=None)[0]
    gram = np.kron(cells.T @ (norm * cells), np.eye(3))
    size, body = float(np.sum(norm * true**2)), truth[:, 0] > 0.1
    between = smoothness(*GRID[:2])
    record: dict = {}
    for name, family in FAMILIES.items():
        m, best = models[name], None
        for turn in range(TURNS):
            waves = problem.scatterings(problem.cells(m))
            residual, j = problem.residual(waves), problem.jacobian(waves)
            seen = seen_from(j, j @ m.ravel() - residual)
            best, mean, sd = at_the_best(seen, between, family, pool, best)
            moved = float(np.sqrt(np.mean((mean - m.ravel()) ** 2 / sd**2)))
            log(f"{name}, turn {turn + 1}: moved {moved:.3f} s.d.")
            if moved < SETTLED or problem.least_stiffness(problem.cells(mean.reshape(-1, 3))) <= 0:
                break
            m = mean.reshape(-1, 3)
        both = averaged(seen, between, family, pool, best)
        mean, covariance, _ = both.average
        log(f"{name}: {both.record}")
        last = problem.cells(mean.reshape(-1, 3))
        residual = problem.residual(problem.scatterings(last))
        record[name] = both.record | {
            "turns": turn + 1,
            "moved": moved,
            "misfit_over_data": float(residual @ residual / problem.n_data),
            "least_stiffness": problem.least_stiffness(last),
            "average": judged(*both.average, truth, gram, body, size),
            "most_probable": judged(*both.at_the_most_probable, truth, gram, body, size),
            "model": np.round(mean.reshape(-1, 3), 4).tolist(),
            "sd": np.round(np.sqrt(np.diag(covariance)).reshape(-1, 3), 4).tolist(),
        }
        for way in ("most_probable", "average"):
            log(f"{name}, {way}: {record[name][way]}")

    # the three parameters not in proportion, in linear theory, with the last Jacobian
    other = unlike(nodes_of(*GRID), truth[:, 0])
    wanted = j @ other.ravel() + np.random.default_rng(5).normal(size=len(j))
    both = averaged(seen_from(j, wanted), between, FAMILIES["together"], pool)
    other_size = float(other.ravel() @ gram @ other.ravel())
    record["unlike"] = both.record | {
        "average": judged(*both.average, other, gram, body, other_size),
        "most_probable": judged(*both.at_the_most_probable, other, gram, body, other_size),
    }
    log(f"unlike: {record['unlike']}")
    return record


def made_up_body(seed: int) -> dict:
    """One body and its numbers, drawn from ``together`` itself, on 27 nodes with 150 made-up data."""
    global WIDE, STEPS
    WIDE, STEPS = 0.5, {6: (500, 800)}
    fixed = np.random.default_rng(41)
    j = fixed.normal(size=(150, 81)) * np.exp(-fixed.uniform(0, 4, size=81))
    rng, family, between = np.random.default_rng([seed, 7]), FAMILIES["together"], smoothness(4, 4)
    partial = np.r_[2 * rng.beta(1.5, 1.5, size=2) - 1, rng.uniform(-1, 1)]
    w = np.r_[WIDE * rng.normal(size=3), np.arctanh(partial)]
    m = np.linalg.solve(between, rng.normal(size=(27, 3))) @ np.linalg.cholesky(family.covariance(w)).T
    seen = seen_from(j, j @ m.ravel() + rng.normal(size=150))
    with ThreadPoolExecutor(1) as pool:
        both = averaged(seen, between, family, pool)
    ways = {"average": both.average, "most_probable": both.at_the_most_probable}
    body = np.arange(27) % 2 == 0
    return {k: judged(*v, m, np.eye(81), body, 1.0)["joint"] for k, v in ways.items()}


def made_up(log: Callable[[str], None]) -> dict:
    """The test of all nodes over many such bodies: for the average its expectation is exactly 1."""
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        got = list(pool.map(made_up_body, range(MADE_UP)))
    out: dict = {"bodies": MADE_UP}
    for way in got[0]:
        v = np.array([g[way] for g in got])
        out[way] = {"joint": float(v.mean()), "standard_error": float(v.std(ddof=1) / np.sqrt(len(v)))}
    log(f"made up: {out}")
    return out


def main() -> None:
    start, bodies = time.perf_counter(), sys.argv[1:] or ["made_up", *inversion.BODIES]

    def log(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    if "made_up" in bodies:
        record = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps(record | {"made_up": made_up(log)}) + "\n")
        bodies = [b for b in bodies if b != "made_up"]
    if not bodies:
        return
    found = json.loads(DESCRIPTIONS.read_text())
    stored = json.loads(inversion.DATA.read_text())
    if stored["described"] != json.loads(json.dumps(inversion.described())):
        raise SystemExit(f"{inversion.DATA}: made with other settings; run measure_interface_inversion.py.")
    ops, rows = zip(*operators(), strict=True)
    log("operators")
    inversion.COARSE, inversion.WORKERS = GRID, 8
    with ThreadPoolExecutor(CHAINS) as pool:
        for body in bodies:
            log(body)
            clean = [np.array(d) @ np.array([1.0, 1.0j]) for d in stored["data"][body]]
            problem = inversion.Problem(list(ops), list(rows), clean, np.array(inversion.BODIES[body]))
            of = found[body]["descriptions"]
            models = {"smooth": of["second"]["model"], "together": of["second together"]["model"]}
            measured = measure(problem, {k: np.array(v) for k, v in models.items()}, pool, log)
            record = json.loads(OUT.read_text()) if OUT.exists() else {}
            OUT.write_text(json.dumps(record | {body: measured}) + "\n")
    log("done")


if __name__ == "__main__":
    main()
