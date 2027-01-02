"""The inversion on a finer grid (scripts/measure_inversion_finer.py), against whole matrices on a small one."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import measure_inversion_finer as finer
import measure_inversion_outline as outline

SIDE = 0.5
NUMBERS = [
    outline.START,
    np.r_[0.1, -0.1, 0.05, np.log([0.7, 0.9, 0.8]), -1.5, 0.5, -1.0, 0.2, -0.3, 0.1, 1.0, -0.5, 0.3],
]


@pytest.fixture(scope="module")
def made():
    """A Jacobian that sees smooth models better than rough ones, as the waves do."""
    rng = np.random.default_rng(8)
    grid = outline.grid_of(6, 4, SIDE)
    n = len(grid.nodes)
    value, vector = np.linalg.eigh(grid.smooth)
    j = (rng.normal(size=(120, 3, n)) * value**0.5 @ vector.T).transpose(0, 2, 1).reshape(120, -1) * 5
    wanted = j @ np.repeat(outline.outline(grid.nodes, outline.START), 3) + rng.normal(size=120)
    seen = finer.noise.seen_from(j, wanted)
    there = finer.directions(j, grid, (1e-3,))[0]
    return grid, seen, finer.Fast(grid, there.f, *there.of(j, wanted), len(j))


def test_the_sine_transform_gives_the_smoothness(made):
    grid, _, fast = made
    half = fast.half(np.eye(len(grid.nodes)))
    np.testing.assert_allclose(half.T @ half, grid.smooth, atol=1e-12)


def test_the_probability_is_that_of_whole_matrices(made):
    grid, seen, fast = made
    for w in NUMBERS:
        assert fast.log_probability(w) == pytest.approx(outline.log_probability(grid, seen, w), abs=1e-3)


def test_the_average_is_that_of_whole_matrices(made):
    grid, seen, fast = made
    means = finer.inversion.nodes_to_cells(6, 4)[::4]
    ws = np.array(NUMBERS)
    model, at_nodes, in_cells = fast.average(ws, means)
    mean, covariance, _ = outline.average(grid, seen, ws)
    sd = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose(model.ravel(), mean, atol=1e-3 * sd.min())
    np.testing.assert_allclose(np.sqrt(at_nodes).ravel(), sd, rtol=1e-3)
    whole = np.kron(means, np.eye(3))
    want = np.sqrt(np.diag(whole @ covariance @ whole.T))
    np.testing.assert_allclose(np.sqrt(in_cells).ravel(), want, rtol=1e-3)


def test_a_model_between_two_grids():
    """A field linear in z, x and y within the old grid is exact at the new nodes away from its edge."""
    old, new = (8, 6, 0.25), (10, 8, 0.2)
    at = outline.nodes_of(*old)
    field = np.stack([at @ [1.0, 2.0, -1.0], at[:, 0], np.ones(len(at))], axis=1)
    got = finer.between_grids(field, old, new)
    there = outline.nodes_of(*new)
    inside = np.all(np.abs(there) <= np.array([0.5, 0.75, 0.75]) + 1e-12, axis=1)
    want = np.stack([there @ [1.0, 2.0, -1.0], there[:, 0], np.ones(len(there))], axis=1)
    assert 0 < inside.sum() < len(there)
    np.testing.assert_allclose(got[inside], want[inside], atol=1e-12)


def test_leaving_out_more_directions_changes_little(made):
    """The two kinds of directions, from a Jacobian with fewer and with more rows than unknowns."""
    grid, _, _ = made
    rng = np.random.default_rng(9)
    n = len(grid.nodes)
    for rows in (100, 400):
        j = rng.normal(size=(rows, 3 * n))
        wanted = rng.normal(size=rows)
        want = [outline.log_probability(grid, finer.noise.seen_from(j, wanted), w) for w in NUMBERS]
        for there, error in zip(finer.directions(j, grid), (1.0, 0.1), strict=True):
            fast = finer.Fast(grid, there.f, *there.of(j, wanted), rows)
            got = [fast.log_probability(w) for w in NUMBERS]
            np.testing.assert_allclose(got, want, atol=5 * error)
