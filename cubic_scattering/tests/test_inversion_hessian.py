"""The Newton step of scripts/measure_inversion_hessian.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from measure_inversion_hessian import newton_step  # noqa: E402

RNG = np.random.default_rng(12)
J = RNG.normal(size=(30, 8))
NORMAL, GRADIENT = J.T @ J, RNG.normal(size=8)
EXTRA = RNG.normal(size=(8, 8))
EXTRA = EXTRA + EXTRA.T


def test_the_step_solves_the_whole_system():
    hessian = NORMAL + 0.5 * EXTRA
    p, ratios, stopped = newton_step(GRADIENT, lambda v: hessian @ v, NORMAL)
    want = np.linalg.solve(hessian, -GRADIENT)
    assert not stopped
    assert np.linalg.norm(p - want) < 0.03 * np.linalg.norm(want)
    assert len(ratios) > 1 and max(abs(x - 1) for x in ratios) > 0.01


def test_without_the_second_part_it_is_the_gauss_newton_step_in_one_product():
    p, ratios, stopped = newton_step(GRADIENT, lambda v: NORMAL @ v, NORMAL)
    np.testing.assert_allclose(p, np.linalg.solve(NORMAL, -GRADIENT), rtol=1e-10)
    np.testing.assert_allclose(ratios, [1.0], rtol=1e-10)


def test_a_negative_curvature_leaves_the_gauss_newton_step():
    p, _, stopped = newton_step(GRADIENT, lambda v: -(NORMAL @ v), NORMAL)
    assert stopped
    np.testing.assert_allclose(p, np.linalg.solve(NORMAL, -GRADIENT), rtol=1e-10)
