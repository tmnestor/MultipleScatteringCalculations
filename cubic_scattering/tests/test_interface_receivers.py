"""The field outside a body near an interface, and a contrast that varies within the cells.

The quick tests give the cells sources drawn at random, without a solve: what they test is the radiation.
"""

import numpy as np
import pytest

from cubic_scattering import interface_receivers as rec
from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel.site import BatchProfile, cell_contrast_coefficients_all
from cubic_scattering.stratified_march import traction_rows

A = ReferenceMedium(5.0, 3.0, 2.5)
B = ReferenceMedium(6.5, 3.6, 2.8)
H = 0.05
OMEGA = A.beta / (6 * H)
BODY = MaterialContrast(2.0, 1.5, 0.1)
#: cells on both sides, clear of the interface by two cells, with gaps
CELLS = np.array([[-3, 0, 0], [-3, 1, 0], [-4, 0, 1], [2, 0, 0], [2, -1, 1], [3, 1, 1]])


def radiating(idx, above, below, omega=OMEGA, p=1, r=1) -> iso.InterfaceResult:
    """Cells with a varying contrast and fields drawn at random: sources without a solve."""
    grid = iso.InterfaceGrid(idx, H, above, below)
    rng = np.random.default_rng(7)
    delta = iso.cell_contrasts(grid, omega, iso.GradedBody(WAVY, BODY, BODY), r)
    n_field = 10 if p == 2 else 4
    psi = (
        rng.standard_normal((len(idx), n_field, 9)) + 1j * rng.standard_normal((len(idx), n_field, 9))
    ) / 3
    return iso.InterfaceResult(grid, omega, delta, np.zeros_like(psi), psi, p, r)


def wavy(x):
    return 0.6 + 0.3 * np.sin(9 * x[:, 0] + 4 * x[:, 1]) * np.cos(7 * x[:, 2])


WAVY = BatchProfile(wavy)


# --- the contrast -------------------------------------------------------------------------------------


@pytest.mark.parametrize("r", [0, 1, 2])
def test_a_uniform_profile_is_the_list_of_contrasts(r):
    grid = iso.InterfaceGrid(CELLS, H, A, B)
    below = MaterialContrast(1.0, 0.5, -0.2)
    body = iso.GradedBody(BatchProfile(lambda x: np.ones(len(x))), BODY, below)
    each = [BODY if a else below for a in grid.in_above]
    got, want = iso.cell_contrasts(grid, OMEGA, body, r), iso.cell_contrasts(grid, OMEGA, each, r)
    assert got.shape == want.shape
    assert np.abs(got - want).max() < 1e-13 * np.abs(want).max()


@pytest.mark.parametrize("r", [1, 2])
def test_a_varying_profile_is_the_whole_space_solvers_projection(r):
    grid = iso.InterfaceGrid(CELLS, H, A, B)
    got = iso.cell_contrasts(grid, OMEGA, iso.GradedBody(WAVY, BODY, BODY), r)
    for side, ref in ((grid.in_above, A), (~grid.in_above, B)):
        want = cell_contrast_coefficients_all(WAVY, grid.centres[side], H, BODY, ref, OMEGA, r)
        assert np.array_equal(got[side], want)
    assert np.abs(got[:, 1:]).max() > 1e-3 * np.abs(got).max()  # the variation is there


def test_a_contrast_that_no_rock_can_have_is_refused():
    grid = iso.InterfaceGrid(CELLS, H, A, B)
    # admissible in A (density 2.5) at -2.6 times 0.9, not at 1: the check is made on each side's own medium
    with pytest.raises(ValueError, match="density"):
        iso.cell_contrasts(grid, OMEGA, iso.GradedBody(WAVY, BODY, MaterialContrast(0, 0, -9.0)), 1)


# --- the field outside --------------------------------------------------------------------------------


def test_the_field_is_continuous_across_the_interface():
    """Displacement and traction just above and just below z = 0, from sources on both sides at once: the direct and
    reflected waves of one side against the transmitted ones of the other."""
    res = radiating(CELLS, A, B)
    lateral = np.array([[0.0, 0.0], [0.13, -0.21], [-0.4, 0.3]])
    eps = 1e-9
    up = rec.scattered_field(res, np.column_stack([np.full(3, -eps), lateral]))
    down = rec.scattered_field(res, np.column_stack([np.zeros(3), lateral]))
    ta, tb = traction_rows(up, A), traction_rows(down, B)
    for part in (slice(0, 3), slice(3, 6)):
        assert np.abs(ta[:, part] - tb[:, part]).max() < 1e-7 * np.abs(ta[:, part]).max()


@pytest.mark.parametrize("p", [1, 2])
def test_without_an_interface_the_field_is_the_whole_spaces(p):
    """A = B: nothing is reflected, and the transmitted wave is the direct one."""
    res = radiating(CELLS, A, A, p=p)
    pts = np.array([[-0.05, 0.1, 0.0], [0.05, 0.3, -0.2], [-0.6, 0.1, 0.1], [0.7, -0.5, 0.4]])
    got = rec.scattered_field(res, pts)
    # every cell taken as if on the side of the receiver, directly
    coef = rec.cell_sources(res)
    src = rec.CellSources(res.grid, res.omega, np.arange(len(CELLS)), coef.shape[1], coef)
    want = rec._direct(src, pts, True, extra=4)
    assert np.abs(got - want).max() < 1e-8 * np.abs(want).max()


def test_the_rule_has_converged_near_and_far():
    res = radiating(CELLS, A, B, omega=3 * OMEGA)
    pts = np.array([[-0.05, 0.1, 0.0], [-0.35, 0.1, 0.1], [2.0, 1.5, -1.0]])
    a, b = rec.scattered_field(res, pts), rec.scattered_field(res, pts, tol=1e-10, refine=1.2)
    assert (np.abs(a - b).max(axis=1) < 1e-7 * np.abs(b).max(axis=1)).all()


def test_a_receiver_too_near_is_refused():
    res = radiating(CELLS, A, B)
    with pytest.raises(ValueError, match="Fix"):
        rec.scattered_field(res, np.array([[-0.25, 0.0, 0.0]]))  # inside a cell
    touching = radiating(np.array([[-1, 0, 0]]), A, B)
    with pytest.raises(ValueError, match="interface"):
        rec.scattered_field(touching, np.array([[0.01, 1.0, 0.0]]))
    with pytest.raises(ValueError, match="shape"):
        rec.scattered_field(res, np.zeros((2, 2)))


def test_cells_without_contrast_do_not_radiate():
    res = radiating(CELLS, A, B)
    res.delta[:] = 0
    assert not rec.scattered_field(res, np.array([[-0.25, 0.0, 0.0]])).any()


@pytest.mark.parametrize("wave", ["P", "SV", "SH"])
def test_the_reference_field_at_points_has_the_solvers_moments(wave):
    grid = iso.InterfaceGrid(CELLS, H, A, B)
    kx, ky = 0.3 * OMEGA / A.alpha, -0.2 * OMEGA / A.alpha
    x, w = np.polynomial.legendre.leggauss(8)
    xi = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    ww = np.einsum("i,j,k->ijk", w, w, w).ravel() * H**3
    want = iso.reference_moments(grid, OMEGA, kx, ky, wave, 4)
    for m, c in enumerate(grid.centres):
        f = rec.reference_field(grid, OMEGA, kx, ky, wave, c + H * xi)
        assert np.abs(ww @ f - want[m, 0]).max() < 1e-12 * np.abs(want[m]).max()


@pytest.mark.slow
def test_the_solvers_own_receiver_cells_agree():
    """The mean field over a cell without contrast, from the solver's blocks, against the points of this module."""
    cells = np.array([[-1, 0, 0], [0, 0, 0], [0, 1, 0], [-4, 1, 0], [3, 0, 1]])
    grid = iso.InterfaceGrid(cells, H, A, B)
    c = iso.InterfaceCouplings(grid, window=isp.Window(0.25), radius=8.0, depth_radius=4.0, workers=4)

    # a graded body in the first three cells, nothing in the two receiver cells
    def body(x):
        inside = (np.abs(x[:, 0]) < 2 * H) & (np.abs(x[:, 2]) < H * 1.001) & (x[:, 1] < 3.001 * H)
        return np.where(inside, wavy(x), 0.0)

    kx, ky = 0.3 * OMEGA / A.alpha, 0.1 * OMEGA / A.alpha
    res = iso.solve_interface(
        c, OMEGA, iso.GradedBody(BatchProfile(body), BODY, BODY), kx, ky, "P", p=1, r=1
    )
    assert np.abs(res.delta[3:]).max() == 0
    x, w = np.polynomial.legendre.leggauss(4)
    xi = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    ww = np.einsum("i,j,k->ijk", w, w, w).ravel() / 8
    for m in (3, 4):
        pts = grid.centres[m] + H * xi
        scattered = ww @ rec.scattered_field(res, pts)
        reference = ww @ rec.reference_field(grid, OMEGA, kx, ky, "P", pts)
        assert np.abs(res.psi[m, 0] - reference - scattered).max() < 1e-6 * np.abs(scattered).max()
