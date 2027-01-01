"""The choice of a description in scripts/measure_inversion_descriptions.py, on a small grid."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from measure_inversion_descriptions import (  # noqa: E402
    choose,
    descriptions,
    evidence,
    judged,
    precision,
    seen_from,
)

GRID = (4, 4, 0.8)  # 27 nodes
RNG = np.random.default_rng(31)
J = RNG.normal(size=(150, 81)) * np.exp(-RNG.uniform(0, 4, size=81))


@pytest.mark.parametrize("name", list(descriptions(*GRID)))
def test_the_gradient_of_the_evidence(name):
    what = descriptions(*GRID)[name]
    seen = seen_from(J, J @ RNG.normal(size=81) + RNG.normal(size=150))
    w = np.r_[what.start, np.zeros(6 * what.together)]
    w = w + 0.3 * RNG.normal(size=len(w))
    _, gradient = evidence(seen, what, w)
    for i in RNG.choice(len(w), size=min(4, len(w)), replace=False):
        h = 1e-4 * (np.arange(len(w)) == i)
        want = (evidence(seen, what, w + h)[0] - evidence(seen, what, w - h)[0]) / 2e-4
        assert gradient[i] == pytest.approx(want, rel=1e-4, abs=1e-5)


def test_the_evidence_is_the_probability_of_the_data():
    """Against the density of the data themselves, covariance s^2 (1 + J R^-1 J^T), for two descriptions."""
    wanted = J @ RNG.normal(size=81) + RNG.normal(size=150)
    got, want = [], []
    for name in ("first", "second"):
        what = descriptions(*GRID)[name]
        got.append(evidence(seen_from(J, wanted), what, what.start)[0])
        c = np.eye(150) + J @ np.linalg.solve(precision(what, what.start), J.T)
        want.append(-75 * np.log(wanted @ np.linalg.solve(c, wanted)) - 0.5 * np.linalg.slogdet(c)[1])
    assert got[1] - got[0] == pytest.approx(want[1] - want[0], rel=1e-8)


def test_the_right_description_is_found_and_its_error_bars_are_right():
    """Bodies drawn from one description: the data prefer it on average, and the shares come out right."""
    both = {k: descriptions(*GRID)[k] for k in ("first", "second")}
    root = np.linalg.cholesky(np.linalg.inv(precision(both["second"], np.array([0.0]))))
    body = np.arange(27) % 2 == 0
    better, shares, joint = [], [], []
    for _ in range(40):
        m = root @ RNG.normal(size=81)
        seen = seen_from(J, J @ m + RNG.normal(size=150))
        value = {}
        for name, what in both.items():
            w = choose(seen, what)
            value[name] = evidence(seen, what, w)[0]
            prior = precision(what, w)
            found = np.linalg.solve(seen.normal + prior, seen.b)
        got = judged(seen, prior, found.reshape(-1, 3), m.reshape(-1, 3), np.eye(81), body, 1.0)
        better.append(value["second"] - value["first"])
        shares.append(got["in_the_body"] + got["outside"])
        joint.append(got["joint"])
    # single draws on so few nodes may go the other way, but not their mean
    assert np.mean(better) > 3 * np.std(better) / np.sqrt(len(better))
    np.testing.assert_allclose(np.mean(shares, axis=0), [0.68, 0.95, 0.68, 0.95], atol=0.08)
    assert np.mean(joint) == pytest.approx(1.0, abs=0.25)
