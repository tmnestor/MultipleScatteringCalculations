"""The step at which scripts/measure_t2_law_3d.py reads the exact second-order term.

The factor of degree-one cells is the error of T2 over E = 4.6e-3 on 8 cells, so an error of the exact T2 enters
it multiplied by about 200. At a step of 1e-3 the cancellation put 0.014 on it.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from measure_t2_law_3d import RADIUS, REF, STEP, THETA, exact_second_order, obs_points, split  # noqa: E402

E_DEGREE_ONE = 4.6e-3
OMEGA = 0.125 * REF.beta / RADIUS


def shift_of_the_factor(d: float) -> float:
    """The largest change of the measured factor, at 0.2 rad, between the step d and the step 0.03."""
    pts = obs_points(5e8 * RADIUS, THETA)
    dirs = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    parts = split(exact_second_order(OMEGA, pts, d), dirs)
    fine = split(exact_second_order(OMEGA, pts, 0.03), dirs)
    worst = max(
        np.linalg.norm(a[0] - b[0]) / np.linalg.norm(b[0]) for a, b in zip(parts, fine, strict=True)
    )
    return float(worst) / E_DEGREE_ONE


def test_the_step_leaves_the_factor_right_to_a_thousandth() -> None:
    assert shift_of_the_factor(STEP) < 1e-3


def test_the_former_step_did_not() -> None:
    """The worst of five steps about the former one, 1e-3: the error of one is rounding noise, small by chance."""
    assert max(shift_of_the_factor(d) for d in (0.8e-3, 0.9e-3, 1e-3, 1.1e-3, 1.2e-3)) > 5e-3
