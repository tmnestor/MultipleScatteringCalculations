"""The first-order distance between inversions with an exact and an approximate Jacobian."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from measure_inversion_jacobians import shift  # noqa: E402


def test_the_shift_is_the_distance_between_the_two_solutions():
    """A weakly nonlinear model with a known Jacobian, iterated to rest with either Jacobian."""
    rng = np.random.default_rng(3)
    a, smooth, alpha = rng.normal(size=(40, 6)), rng.normal(size=(9, 6)), 0.5
    observed = a @ rng.normal(size=6) + 0.3 * rng.normal(size=40)
    bend = rng.normal(size=(40, 6))
    for eps, tolerance in ((1e-3, 1e-2), (1e-4, 1e-3)):

        def data(m, eps=eps):
            return a @ m + eps * bend @ m**2

        def jacobian(m, eps=eps):
            return a + 2 * eps * bend * m

        found = []
        for exact in (True, False):
            m = np.zeros(6)
            for _ in range(60):
                j = jacobian(m) if exact else a
                m = np.linalg.solve(j.T @ j + alpha * smooth.T @ smooth, j.T @ (j @ m - data(m) + observed))
            found.append(m)
        exact, cheap = found
        got = shift(jacobian(cheap), a, data(cheap) - observed, smooth, alpha)
        # the exact solution is the cheap one moved by minus the shift
        assert np.linalg.norm(got) > 1e-7
        np.testing.assert_allclose(cheap - exact, got, rtol=0, atol=5 * tolerance * np.linalg.norm(got))
