"""The outline that the data find (scripts/measure_inversion_outline.py), on a small grid."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import measure_inversion_outline as outline  # noqa: E402
from measure_inversion_averaging import log_probability, reduced, smoothness  # noqa: E402
from measure_inversion_descriptions import seen_from  # noqa: E402

GRID = outline.grid_of(4, 4, 0.8)  # 27 nodes
RNG = np.random.default_rng(51)
J = RNG.normal(size=(150, 81)) * np.exp(-RNG.uniform(0, 4, size=81))
SEEN = seen_from(J, J @ RNG.normal(size=81) + RNG.normal(size=150))
W = outline.START + 0.2 * RNG.normal(size=15)


def test_the_fit_gives_a_nodal_field_back():
    """A field that is linear in each direction between the nodes and zero on the box is its own fit."""
    values = RNG.normal(size=27)
    whole = np.zeros((5, 5, 5))
    whole[1:-1, 1:-1, 1:-1] = values.reshape(3, 3, 3)
    place = GRID.points / 0.8 + 2
    low = np.minimum(np.floor(place).astype(int), 3)
    part = place - low
    at = np.zeros(len(place))
    for corner in np.ndindex(2, 2, 2):
        share = np.prod(np.where(corner, part, 1 - part), axis=1)
        at += share * whole[tuple((low + corner).T)]
    np.testing.assert_allclose(GRID.fitted(at), values, atol=1e-12)


def test_the_outline_is_one_inside_and_zero_outside():
    w = outline.MIDDLE.copy()
    w[:3], w[6] = (0.1, -0.2, 0.3), np.log(0.02)
    x = np.array([[0.1, -0.2, 0.3], [0.1, 0.5, 0.3], [0.1, 0.7, 0.3], [-0.9, -0.2, 0.3]])
    np.testing.assert_allclose(outline.outline(x, w), [1, 1, 0, 0], atol=1e-3)


def test_the_short_way_to_the_probability():
    want = outline.at(GRID, SEEN, W).value
    assert outline.log_probability(GRID, SEEN, W) == pytest.approx(want, abs=1e-8)


def test_the_gradient():
    _, got = outline.gradient(GRID, SEEN, W)
    for i in range(15):
        h = 1e-4 * (np.arange(15) == i)
        want = (outline.at(GRID, SEEN, W + h).value - outline.at(GRID, SEEN, W - h).value) / 2e-4
        assert got[i] == pytest.approx(want, rel=1e-4, abs=1e-4)


def test_with_the_smooth_covariance_the_probability_is_that_of_the_smooth_description(monkeypatch):
    """Constants included, so that the two descriptions can be compared."""
    between = smoothness(4, 4)
    covariance = np.linalg.inv(between @ between)
    monkeypatch.setattr(outline, "between_nodes", lambda *_: covariance)
    w = np.r_[outline.MIDDLE, W[9:]]
    want = log_probability(reduced(SEEN, between, 1e-13), outline.TOGETHER, W[9:])
    assert outline.at(GRID, SEEN, w).value == pytest.approx(want, abs=1e-7)


def test_the_greatest_probability_is_one():
    best, bend = outline.most_probable(GRID, SEEN, outline.START)
    top = outline.at(GRID, SEEN, best).value
    assert top > outline.at(GRID, SEEN, outline.START).value
    assert np.linalg.eigvalsh(bend).min() > 0
    for step in np.random.default_rng(2).normal(size=(20, 15)):
        assert outline.at(GRID, SEEN, best + 0.1 * step).value < top + 1e-3


def test_the_average_of_one_set_of_numbers_is_its_gaussian():
    mean, covariance, drawn = outline.average(GRID, SEEN, np.repeat(W[None], 3000, axis=0))
    here = outline.at(GRID, SEEN, W)
    prior = np.kron(np.linalg.inv(here.k), np.linalg.inv(outline.TOGETHER.covariance(W[9:])))
    np.testing.assert_allclose(mean, np.linalg.solve(SEEN.normal + prior, SEEN.b), atol=1e-7)
    np.testing.assert_allclose(covariance, here.s2 * np.linalg.inv(SEEN.normal + prior), atol=1e-7)
    z = np.linalg.solve(np.linalg.cholesky(covariance), (drawn - mean).T)
    np.testing.assert_allclose(z @ z.T / 3000, np.eye(81), atol=0.12)


def curved(w):
    """x and y - x^2 / 2 are independent unit Gaussians."""
    return -0.5 * (w[0] ** 2 + (w[1] - 0.5 * w[0] ** 2) ** 2)


def test_the_samples_are_exact_with_a_poor_stand_in(monkeypatch):
    """The stand-in is fitted to the wrong target; the samples must still be those of the right one."""
    monkeypatch.setattr(outline, "INNER", 20)
    rng = np.random.default_rng(3)
    ws = rng.normal(size=(400, 2)) * [1.0, 1.5] + [0.0, 0.5]
    wrong = np.array([0.6 * curved(w) + 0.3 * w[0] for w in ws])
    stand_in = outline.StandIn(ws, wrong)
    with ThreadPoolExecutor(2) as pool:
        chains, taken = outline.with_stand_in(curved, np.zeros((40, 2)), stand_in, 1500, rng, pool)
    x, y = chains[:, 50:].reshape(-1, 2).T
    straight = y - 0.5 * x**2
    assert 0.2 < taken < 0.95
    np.testing.assert_allclose([x.mean(), straight.mean()], 0.0, atol=0.04)
    np.testing.assert_allclose([x.var(), straight.var()], 1.0, atol=0.06)
    assert np.mean(np.abs(x) > 2) == pytest.approx(0.0455, abs=0.006)


def test_the_stand_in_is_exact_for_a_cubic():
    rng = np.random.default_rng(4)
    ws = rng.normal(size=(300, 3))
    values = -0.5 * np.sum(ws**2, axis=1) + 0.05 * ws[:, 0] * ws[:, 1] * ws[:, 2]
    stand_in = outline.StandIn(ws, values)
    z = (ws - stand_in.centre) @ stand_in.back.T
    near = np.linalg.norm(z, axis=1) < stand_in.reach
    want = (values - values.max()) / outline.WIDER
    np.testing.assert_allclose(stand_in(z)[near], want[near], atol=1e-2)


def test_the_means_over_cells():
    """A zigzag between the nodes is an error there but not in the cells; bars against whole matrices."""
    to_cells = outline.inversion.nodes_to_cells(4, 4)
    sign = (-1.0) ** np.sum(list(np.ndindex(3, 3, 3)), axis=1)
    truth = np.ones((27, 3))
    truth[18:] = 0.0  # the deepest layer of nodes, so that the deepest 16 cells lie outside
    a = RNG.normal(size=(81, 81))
    covariance = a @ a.T
    got = outline.in_cells((truth + 0.3 * sign[:, None]).ravel(), covariance, truth, to_cells)
    assert got["cells"] == [48, 16]
    # only the 8 corner cells touch a single inner node; in the 56 others the zigzag cancels
    one = 0.3 / 8
    np.testing.assert_allclose(got["rms_error"], [one * np.sqrt(4 / 48), one * np.sqrt(4 / 16)], rtol=1e-10)
    whole = np.kron(to_cells[::4], np.eye(3))
    want = np.sqrt(np.diag(whole @ covariance @ whole.T)).reshape(64, 3)
    body = (to_cells[::4] @ truth).max(axis=1) > 0.1
    np.testing.assert_allclose(
        got["rms_sd"], [np.sqrt(np.mean(want[body] ** 2)), np.sqrt(np.mean(want[~body] ** 2))]
    )


def test_the_misfit_of_form_vanishes_for_an_outline():
    grid = outline.grid_of(6, 6, 0.5)
    w = np.r_[0.05, -0.1, 0.0, np.log([0.7, 0.8, 0.9]), np.log(0.3), -2.0, -4.0]
    truth = grid.fitted(outline.outline(grid.points, w))
    to_cells = outline.inversion.nodes_to_cells(6, 6)
    start = w + np.r_[0.05, 0.05, -0.05, 0.1, -0.1, 0.1, 0.2, 0.0, 0.0]
    got = outline.misfit_of_form(grid, truth, to_cells, start)
    assert max(got.values()) < 1e-5
