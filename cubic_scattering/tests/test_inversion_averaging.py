"""Averages over the numbers of a description (scripts/measure_inversion_averaging.py), on a small grid."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import measure_inversion_averaging as averaging  # noqa: E402
from measure_inversion_descriptions import Seen, seen_from  # noqa: E402

BETWEEN = averaging.smoothness(4, 4)  # 27 nodes
RNG = np.random.default_rng(41)
J = RNG.normal(size=(150, 81)) * np.exp(-RNG.uniform(0, 4, size=81))
W = np.array([0.3, -0.2, 0.1, 1.2, -0.7, 0.9])


@pytest.fixture(scope="module")
def pool():
    with ThreadPoolExecutor(4) as it:
        yield it


@pytest.mark.parametrize(("name", "w"), [("smooth", W[:1]), ("together", W)])
def test_the_small_form_is_the_whole_one(pool, name, w):
    """Differences of the probability, the mean and the covariance against the full matrices."""
    family = averaging.FAMILIES[name]
    seen = seen_from(J, J @ RNG.normal(size=81) + RNG.normal(size=150))
    data = averaging.reduced(seen, BETWEEN, 1e-12)

    def whole(w):
        prior = np.kron(BETWEEN @ BETWEEN, np.linalg.inv(family.covariance(w)))
        m = np.linalg.solve(seen.normal + prior, seen.b)
        least = seen.square - seen.b @ m
        value = 0.5 * np.linalg.slogdet(prior)[1] - 0.5 * np.linalg.slogdet(seen.normal + prior)[1]
        value += family.weight(w) - 75 * np.log(least)
        return value, m, least / 148 * np.linalg.inv(seen.normal + prior)

    got = [averaging.log_probability(data, family, v) for v in (w, 0.5 * w)]
    assert got[0] - got[1] == pytest.approx(whole(w)[0] - whole(0.5 * w)[0], rel=1e-7)
    mean, covariance, _ = averaging.average(data, family, w[None], pool)
    np.testing.assert_allclose(mean, whole(w)[1], atol=1e-7)
    np.testing.assert_allclose(covariance, whole(w)[2], atol=1e-7)
    # a tie between the parameters beyond what can be inverted is no obstacle
    tied = np.array([0.0, 0.0, 0.0, 20.0, 20.0, 20.0])
    assert np.isfinite(averaging.log_probability(data, averaging.FAMILIES["together"], tied))


def test_the_models_drawn_have_the_mean_and_the_covariance(pool):
    family = averaging.FAMILIES["together"]
    seen = seen_from(J, J @ RNG.normal(size=81) + RNG.normal(size=150))
    data = averaging.reduced(seen, BETWEEN, 1e-12)
    mean, covariance, drawn = averaging.average(data, family, np.repeat(W[None], 4000, axis=0), pool)
    z = np.linalg.solve(np.linalg.cholesky(covariance), (drawn - mean).T)
    np.testing.assert_allclose(z.mean(axis=1), 0, atol=0.08)
    np.testing.assert_allclose(z @ z.T / 4000, np.eye(81), atol=0.12)


def test_every_correlation_matrix_is_equally_probable_before_the_data(pool, monkeypatch):
    """Without data the chains sample the weight; for uniform 3 x 3 R each correlation has variance 1/4."""
    monkeypatch.setattr(averaging, "STEPS", {6: (1000, 6000)})
    family = averaging.FAMILIES["together"]
    chains, agreement = averaging.sample(family.weight, np.zeros(6), pool)
    assert agreement["spread_of_chains"] < 1.05
    s = np.array([family.covariance(np.r_[0, 0, 0, w[3:]]) for w in chains[:, ::10].reshape(-1, 6)])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert np.mean(s[:, i, j]) == pytest.approx(0.0, abs=0.05)
        assert np.var(s[:, i, j]) == pytest.approx(0.25, abs=0.03)
    assert np.std(chains[:, :, 0]) == pytest.approx(averaging.WIDE, rel=0.1)


def test_the_average_has_the_right_error_bars(pool, monkeypatch):
    """Numbers drawn from their weight, bodies from the description: the covariance is that of the error."""
    monkeypatch.setattr(averaging, "STEPS", {6: (300, 300)})
    monkeypatch.setattr(averaging, "DRAWS", 60)
    monkeypatch.setattr(averaging, "WIDE", 0.5)
    family = averaging.FAMILIES["together"]
    back = np.linalg.inv(BETWEEN)
    body = np.arange(27) % 2 == 0
    shares, joint = [], []
    for _ in range(10):
        t = np.r_[2 * RNG.beta(1.5, 1.5, size=2) - 1, RNG.uniform(-1, 1)]
        w = np.r_[RNG.normal(size=3) * averaging.WIDE, np.arctanh(t)]
        m = back @ RNG.normal(size=(27, 3)) @ np.linalg.cholesky(family.covariance(w)).T
        seen = seen_from(J, J @ m.ravel() + RNG.normal(size=150))
        both = averaging.averaged(seen, BETWEEN, family, pool)
        got = averaging.judged(*both.average, m, np.eye(81), body, 1.0)
        shares.append(got["in_the_body"] + got["outside"])
        joint.append(got["joint"])
    np.testing.assert_allclose(np.mean(shares, axis=0), [0.68, 0.95, 0.68, 0.95], atol=0.09)
    assert np.mean(joint) == pytest.approx(1.0, abs=0.3)


def test_seen_is_what_the_small_form_takes():
    seen = seen_from(J, np.ones(150))
    data = averaging.reduced(seen, BETWEEN, 1e-12)
    assert isinstance(seen, Seen)
    assert data.rest + data.c @ data.c == pytest.approx(150.0)
