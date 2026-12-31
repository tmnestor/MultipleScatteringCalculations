"""The weight and the covariance of scripts/measure_inversion_uncertainty.py, on small dense problems."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from measure_inversion_uncertainty import corrections, evidence  # noqa: E402

RNG = np.random.default_rng(21)
J, SMOOTH = RNG.normal(size=(40, 12)), RNG.normal(size=(20, 12))
J[:, 6:] *= 1e-2  # half the unknowns are hardly seen


def test_the_evidence_is_the_probability_of_the_data():
    """Against the Gaussian density of the data themselves, covariance s^2 (1 + J (alpha D^T D)^-1 J^T)."""
    alphas = np.array([0.1, 1.0, 10.0])
    wanted = J @ RNG.normal(size=12) + RNG.normal(size=40)
    got, scales = evidence(J, wanted, SMOOTH, alphas)
    want, want_scales = [], []
    for a in alphas:
        c = np.eye(40) + J @ np.linalg.solve(a * SMOOTH.T @ SMOOTH, J.T)
        s2 = wanted @ np.linalg.solve(c, wanted) / 40  # the most probable s^2
        want_scales.append(s2)
        want.append(-0.5 * 40 * np.log(s2) - 0.5 * np.linalg.slogdet(c)[1])
    np.testing.assert_allclose(scales, want_scales, rtol=1e-9)
    np.testing.assert_allclose(np.diff(got), np.diff(want), rtol=1e-8)


def test_the_most_probable_weight_is_that_of_the_models_drawn():
    """Over many models drawn with a known weight and noise, the median of what is found."""
    alpha, s = 5.0, 1.3
    root = np.linalg.cholesky(np.linalg.inv(alpha * SMOOTH.T @ SMOOTH))
    alphas = 10.0 ** np.arange(-2, 4, 0.05)
    found = []
    for _ in range(300):
        wanted = s * (J @ root @ RNG.normal(size=12) + RNG.normal(size=40))
        logs, scales = evidence(J, wanted, SMOOTH, alphas)
        found.append((alphas[np.argmax(logs)], np.sqrt(scales[np.argmax(logs)])))
    middle = np.median(found, axis=0)
    assert 0.6 * alpha < middle[0] < 1.6 * alpha
    assert 0.9 * s < middle[1] < 1.1 * s


def test_the_corrections_give_the_inverse_of_the_full_hessian():
    normal = J.T @ J + SMOOTH.T @ SMOOTH
    extra = RNG.normal(size=(12, 12))
    extra = 0.5 * (extra + extra.T)
    calls = []

    def product(v):
        calls.append(1)
        return extra @ v

    half, full = corrections(product, normal, 12)
    assert len(calls) == 12 and len(half[0]) == 6
    x, u = full
    got = np.linalg.inv(normal) - (u * (x / (1 + x))) @ u.T
    np.testing.assert_allclose(got, np.linalg.inv(normal + extra), rtol=1e-6, atol=1e-10)
