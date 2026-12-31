"""The pieces of the small inversion (scripts/measure_interface_inversion.py) that are not in the package."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from measure_interface_inversion import (
    COARSE,
    Problem,
    differences,
    grid_of,
    nodes_to_cells,
    phases,
    waves_at,
)  # noqa: E402

ACROSS, DEEP = 4, 2


def test_the_cells_take_the_projection_of_the_field_joined_linearly_between_nodes():
    m = np.random.default_rng(3).normal(size=(DEEP - 1, ACROSS - 1, ACROSS - 1))
    nodes = np.pad(m, 1)  # zero on the box
    x, w = np.polynomial.legendre.leggauss(3)
    want = np.zeros((DEEP, ACROSS, ACROSS, 4))
    for cell in np.ndindex(DEEP, ACROSS, ACROSS):
        corners = nodes[tuple(slice(c, c + 2) for c in cell)]
        for i in np.ndindex(3, 3, 3):
            xi = x[list(i)]
            hats = [np.array([1 - s, 1 + s]) / 2 for s in xi]
            value = np.einsum("abc,a,b,c", corners, *hats)
            want[cell] += np.prod(w[list(i)]) / 8 * value * np.array([1, 3 * xi[0], 3 * xi[1], 3 * xi[2]])
    got = nodes_to_cells(ACROSS, DEEP) @ m.ravel()
    np.testing.assert_allclose(got.reshape(want.shape), want, atol=1e-14)


def test_the_smoothing_sums_the_squared_steps_between_nodes_and_to_the_box():
    m = np.random.default_rng(4).normal(size=(DEEP - 1, ACROSS - 1, ACROSS - 1))
    nodes = np.pad(m, 1)
    want = sum(np.sum(np.diff(nodes, axis=a) ** 2) for a in range(3))
    got = np.sum((differences(ACROSS, DEEP) @ m.ravel()) ** 2)
    np.testing.assert_allclose(got, want, rtol=1e-13)


def test_data_of_two_grids_refer_to_the_same_point():
    """The phase of the solver's wave at the centre of the body, half a cell before its origin, is taken out."""
    omega = 6.0
    for side in (0.2, 0.4):
        for (kx, ky, _), phase in zip(waves_at(omega), phases(omega, side), strict=True):
            at_the_centre = np.exp(1j * (kx + ky) * (-side / 2))
            np.testing.assert_allclose(at_the_centre * phase, 1.0, rtol=1e-14)


def test_the_least_stiffness_finds_a_corner_without_rigidity():
    """Nothing changed gives one; mu taken to zero at one corner of one cell of medium A gives zero there."""
    problem = Problem.__new__(Problem)
    problem.grid, problem.core = grid_of(*COARSE[:2]), np.ones(3)
    model = np.zeros((len(problem.grid.idx), 4, 3))
    assert problem.least_stiffness(model) == 1.0
    cell = int(np.flatnonzero(problem.grid.idx[:, 0] < 0)[0])
    mu = 2.5 * 3.0**2
    model[cell, :, 1] = -mu * np.array([0.25, 0.25, 0.25, 0.25])  # the sum at the corner (1, 1, 1)
    np.testing.assert_allclose(problem.least_stiffness(model), 0.0, atol=1e-14)
