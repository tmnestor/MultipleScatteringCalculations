"""Cells that end at the surface: the parts, their coupling against direct sums, and the far field."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel import cut_cell as cc
from cubic_scattering.graded_voxel import cut_piece as cp
from cubic_scattering.graded_voxel import fft
from cubic_scattering.graded_voxel.farfield import graded_far_field
from cubic_scattering.graded_voxel.kernel import point_kernel_backend
from cubic_scattering.graded_voxel.solver import GradedVoxelResult

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
CONTRAST = MaterialContrast(Dlambda=2.0e10, Dmu=1.5e10, Drho=300.0)
RADIUS = 10.0
OMEGA = 0.5 * REF.beta / RADIUS
AXIS = np.array([1.0, 0.0, 0.0])
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_the_parts_of_a_sphere_have_its_volume_and_centre() -> None:
    p = cp.sphere_pieces(RADIUS, 8, 4)
    assert p.volumes.sum() == pytest.approx(4.0 / 3.0 * np.pi * RADIUS**3, rel=2e-4)
    first = p.volumes @ p.centres + (2.0 * p.h) ** 3 * p.h * p.linear[:, 1:].sum(axis=0) / 3.0
    np.testing.assert_allclose(first / p.volumes.sum() / RADIUS, 0.0, atol=1e-12)
    # every part has its centre of mass inside the sphere
    x_mean = p.centres + p.h * p.linear[:, 1:] / (3.0 * p.linear[:, :1])
    assert np.all(np.linalg.norm(x_mean, axis=1) < RADIUS)


def test_the_sub_cells_hold_what_the_cell_holds() -> None:
    p = cp.sphere_pieces(RADIUS, 6, 4)
    np.testing.assert_allclose(p.sub_fractions.mean(axis=(1, 2, 3)), p.linear[p.cut, 0], atol=1e-14)
    xi = (2.0 * np.arange(4) + 1.0) / 4.0 - 1.0
    # centre of mass from the sub-cells' centres: within a sub-cell of the exact one
    for axis in range(3):
        shape = [1, 1, 1, 1]
        shape[axis + 1] = 4
        got = 3.0 * (p.sub_fractions * xi.reshape(shape)).mean(axis=(1, 2, 3))
        np.testing.assert_allclose(got, p.linear[p.cut, 1 + axis], atol=0.1)


def test_every_offset_is_reached_from_its_canonical_one() -> None:
    for offset in ((0, 0, 0), (1, -2, 0), (-1, -1, 2), (0, 0, -2), (2, 1, -1)):
        key = np.array(sorted((abs(o) for o in offset), reverse=True), dtype=float)
        np.testing.assert_array_equal(cp._permutation(offset) @ key, offset)


def test_near_blocks_equal_the_direct_sum_over_sub_cells() -> None:
    """One cut pair, summed sub-cell by sub-cell without the FFT."""
    s, reach = 2, 1
    p = cp.sphere_pieces(RADIUS, 4, s)
    canonical = fft.canonical_blocks(4, p.h, OMEGA, REF, 10, 4)
    ci, cj, near = cp.near_corrections(p, OMEGA, REF, canonical, reach)
    fine: dict = fft.offset_blocks(2 * s, p.h / s, OMEGA, REF)
    where = {int(c): k for k, c in enumerate(p.cut)}
    rng = np.random.default_rng(1)
    pairs = [k for k in range(len(ci) - len(p.cut)) if ci[k] != cj[k]]
    for k in rng.choice(pairs, 4, replace=False):
        i, j = int(ci[k]), int(cj[k])
        o = p.grid_idx[i] - p.grid_idx[j]
        phi = [p.sub_fractions[where[c]] if c in where else np.ones((s, s, s)) for c in (i, j)]
        want = np.zeros((9, 9), dtype=complex)
        for m in np.ndindex(s, s, s):
            for q in np.ndindex(s, s, s):
                want += (
                    phi[0][m]
                    * phi[1][q]
                    * fine[tuple(int(v) for v in s * o + np.array(m) - np.array(q))][0, 0]
                )
        coarse = fft._transform(cp._permutation(tuple(o)), canonical[tuple(sorted(abs(o))[::-1])])
        want -= np.einsum("b,c,bcij->ij", p.linear[i], p.linear[j], coarse[:4, :4])
        np.testing.assert_allclose(near[k], want, atol=1e-10 * np.abs(want).max())


def test_whole_cells_need_no_correction() -> None:
    """Two whole cells: sub-cells and linear functions are the same thing."""
    p = cp.sphere_pieces(RADIUS, 4, 2)
    canonical = fft.canonical_blocks(4, p.h, OMEGA, REF, 10, 4)
    whole = cp.Pieces(
        p.grid_idx, p.centres, p.h, 4, p.linear.copy(), p.cut, np.ones_like(p.sub_fractions), p.normals
    )
    whole.linear[:] = [1.0, 0.0, 0.0, 0.0]
    _, _, near = cp.near_corrections(whole, OMEGA, REF, canonical, 1)
    scale = np.abs(canonical[(0, 0, 0)][0, 0]).max(axis=1)[:, None] + 1e-300
    assert np.abs(near / scale).max() < 1e-6


def test_a_grid_plane_through_one_cell_gives_the_laminate() -> None:
    """The self term: e = E - (1 - f) G dC e, whose mean stress excess is the laminate's."""
    f, n = 0.3, AXIS
    c0 = cc.isotropic_stiffness(REF.lam, REF.mu)
    c1 = cc.isotropic_stiffness(REF.lam + CONTRAST.Dlambda, REF.mu + CONTRAST.Dmu)
    g = cc.to_voigt(cc.oblique_operator(c0, n))
    w = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    dc = cc.to_voigt(c1 - c0)
    held = np.linalg.inv(np.eye(6) + (1.0 - f) * (w[:, None] * g * w) @ dc)
    want = cc.to_voigt(cc.cut_cell_stiffness(c1, c0, f, "laminate", n) - c0)
    np.testing.assert_allclose(f * dc @ held, want, atol=1e-6 * np.abs(want).max())


def test_the_contrast_operator_is_the_cut_cells_own() -> None:
    want = cc.cut_cell_contrasts(np.ones(1), AXIS[None], CONTRAST, REF, OMEGA, "arithmetic")[0, 0]
    np.testing.assert_allclose(cp.contrast_matrix(CONTRAST, OMEGA), want, atol=1e-12 * np.abs(want).max())


@pytest.mark.skipif(point_kernel_backend() != "fortran", reason="needs the compiled product")
def test_the_solve_satisfies_the_dense_system_and_slivers_do_no_harm() -> None:
    """The FFT product and the stored corrections against a matrix assembled block by block."""
    n, reach = 4, 1
    p = cp.sphere_pieces(RADIUS, n, 2)
    res = cp.solve_pieces(p, OMEGA, REF, CONTRAST, AXIS, AXIS, "P", reach, gmres_tol=1e-12)
    assert res.timings["products"] < 25
    canonical = fft.canonical_blocks(n, p.h, OMEGA, REF, 10, 4)
    count = len(p.centres)
    k = np.zeros((count, count, 9, 9), dtype=complex)
    for i in range(count):
        for j in range(count):
            o = p.grid_idx[i] - p.grid_idx[j]
            block = fft._transform(cp._permutation(tuple(o)), canonical[tuple(sorted(abs(o))[::-1])])[
                :4, :4
            ]
            k[i, j] = np.einsum("b,c,bcij->ij", p.linear[i], p.linear[j], block)
    ci, cj, near = cp.near_corrections(p, OMEGA, REF, canonical, reach)
    np.add.at(k, (ci, cj), near)
    a = -(k @ res.contrast_op).transpose(0, 2, 1, 3).reshape(9 * count, 9 * count)
    a[np.arange(9 * count), np.arange(9 * count)] += np.repeat(p.volumes, 9)
    want = np.linalg.solve(a, cp.incident_states(p, OMEGA, REF, AXIS, AXIS, "P").ravel()).reshape(count, 9)
    size = np.abs(want).max(axis=0)
    np.testing.assert_allclose(res.states / size, want / size, atol=1e-7)


@pytest.mark.skipif(point_kernel_backend() != "fortran", reason="needs the compiled product")
def test_the_far_field_is_the_graded_voxels_own() -> None:
    p = cp.sphere_pieces(RADIUS, 4, 2)
    res = cp.solve_pieces(p, OMEGA, REF, CONTRAST, AXIS, AXIS, "P", 1)
    delta = np.einsum("nc,ij->ncij", p.linear, res.contrast_op).astype(complex)
    psi = np.pad(res.states[:, None], ((0, 0), (0, 3), (0, 0)))
    cells = GradedVoxelResult(p.centres, p.grid_idx, p.h, OMEGA, REF, delta, psi, 0, 1)
    dirs, r = np.array([[1.0, 0.0, 0.0], [0.3, -0.5, 0.7]]), 1e8
    want = sum(graded_far_field(cells, dirs, r, AXIS, AXIS, "P"))
    np.testing.assert_allclose(cp.piece_far_field(res, dirs, r), want, atol=1e-9 * np.abs(want).max())


def stored(ka: float, scale: float, reach: int = 2, s: int = 4) -> dict[int, dict]:
    rows = json.loads((SCRIPTS / "measure_cut_piece_sphere.json").read_text())["rows"]
    want = (ka, scale, reach, s)
    return {r["across"]: r for r in rows if (r["ka_s"], r["contrast_scale"], r["reach"], r["s"]) == want}


@pytest.mark.parametrize("ka", [0.5, 2.0])
@pytest.mark.parametrize("scale", [1.0, 8.0])
def test_the_stored_sphere_says_second_order(ka: float, scale: float) -> None:
    """The result: the solved error at a sharp surface falls as the square of the cell, below every averaged medium."""
    rows = stored(ka, scale)
    assert sorted(rows) == [4, 8, 16, 32, 64]
    # 1.85 at the lowest: the error of the 4 sub-cells, see test_the_stored_settings_are_converged
    assert np.log2(rows[16]["error"] / rows[64]["error"]) / 2.0 == pytest.approx(2.0, abs=0.16)
    cases = json.loads((SCRIPTS / "measure_cut_cell_sphere.json").read_text())["cases"]
    case = next(c for c in cases if (c["ka_s"], c["contrast_scale"]) == (ka, scale))
    for rule in ("arithmetic", "oblique"):
        for row in case["rules"][rule]["rows"]:
            assert rows[row["across"]]["error"] < row["error"] / 3.0


def test_the_stored_settings_are_converged() -> None:
    """Twice the sub-cells, and one more cell of reach, move the solved error by less than a fifth."""
    base = stored(0.5, 8.0)[32]["error"]
    assert stored(0.5, 8.0, s=8)[32]["error"] == pytest.approx(base, rel=0.2)
    fine = stored(0.5, 8.0, s=8)
    assert np.log2(fine[32]["error"] / fine[64]["error"]) == pytest.approx(2.0, abs=0.05)
    assert stored(0.5, 8.0, reach=3)[32]["error"] == pytest.approx(base, rel=0.02)


def test_the_figure_draws_the_stored_errors() -> None:
    spec = importlib.util.spec_from_file_location(
        "plot_cut_cell_figure", SCRIPTS / "plot_cut_cell_figure.py"
    )
    assert spec is not None and spec.loader is not None
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    for ka, scale in plot.CASES:
        rows = plot.table(ka, scale)
        assert [r["n"] for r in rows] == [4, 8, 16, 32, 64]
        drawn = (plot.FIGURES / f"data_cutcell_ka{ka:g}_scale{scale:g}.dat").read_text().splitlines()
        assert drawn[0].split() == list(rows[0])
        got = np.array([line.split() for line in drawn[1:]], dtype=float)
        np.testing.assert_allclose(got, [list(r.values()) for r in rows], rtol=1e-5)


def test_the_stored_check_by_the_fine_grid_agrees() -> None:
    """The split product against every pair over its exact shape: the difference falls far faster than the error."""
    rows = json.loads((SCRIPTS / "check_cut_piece_by_fine_grid.json").read_text())["rows"]
    four, eight, high = rows
    assert [(r["ka_s"], r["across"]) for r in rows] == [(0.5, 4), (0.5, 8), (2.0, 8)]
    assert four["extrapolation"] < 0.1 * four["difference"]
    assert eight["difference"] < four["difference"] / 10.0
    for row in (eight, high):
        assert row["difference"] < 0.03 * row["error_split"]
