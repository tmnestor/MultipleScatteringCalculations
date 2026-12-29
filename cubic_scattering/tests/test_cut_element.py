"""Polynomial cells that end at the surface: exact moments, the bases, the near blocks and the solve."""

import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel import cut_cell as cc
from cubic_scattering.graded_voxel import cut_element as ce
from cubic_scattering.graded_voxel import fft
from cubic_scattering.graded_voxel.basis import contrast_values, field_in_monomials
from cubic_scattering.graded_voxel.kernel import point_kernel_backend

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
CONTRAST = MaterialContrast(Dlambda=2.0e10, Dmu=1.5e10, Drho=300.0)
RADIUS = 10.0
OMEGA = 0.5 * REF.beta / RADIUS
AXIS = np.array([1.0, 0.0, 0.0])
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
FORTRAN = pytest.mark.skipif(point_kernel_backend() != "fortran", reason="needs the compiled product")


def test_the_moments_of_the_parts_add_up_to_the_spheres() -> None:
    """Volume and int |x|^2, exact to rounding, and the parts of a sub-divided cell to the cell's own."""
    e = ce.sphere_elements(RADIUS, 4, 4)
    exps = ce.exponents(2)
    assert e.volumes.sum() == pytest.approx(4.0 / 3.0 * np.pi * RADIUS**3, rel=1e-11)
    squares = e.moments[:, [k for k, x in enumerate(exps) if max(x) == 2]].sum(axis=1)
    x2 = (
        (e.centres**2).sum(axis=1) * e.moments[:, 0]
        + 2.0 * e.h * np.einsum("ni,ni->n", e.centres, e.moments[:, 1:4])
        + e.h**2 * squares
    )
    assert x2.sum() * (2.0 * e.h) ** 3 == pytest.approx(4.0 / 5.0 * np.pi * RADIUS**5, rel=1e-11)
    for sub in e.sub_moments:
        np.testing.assert_allclose(sub[..., 0].mean(axis=(1, 2, 3)), e.moments[e.cut, 0], atol=1e-8)


@pytest.mark.slow
def test_the_moments_of_one_box_against_a_fine_sum() -> None:
    """A box in each of two octants, every monomial to degree three."""
    h, m = 1.25, 160
    centres = np.array([[3.75, 8.75, 1.25], [-6.25, 3.75, -6.25]])
    got = ce.box_in_sphere_moments(centres, h, RADIUS, 3)
    x = (np.arange(m) + 0.5) / m * 2.0 - 1.0
    grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    for row, c in zip(got, centres, strict=True):
        chi = np.linalg.norm(c + h * grid, axis=1) < RADIUS
        want = [np.mean(chi * np.prod(grid ** np.array(e), axis=1)) for e in ce.exponents(3)]
        np.testing.assert_allclose(row, want, atol=2e-4)


def test_a_box_across_a_coordinate_plane_is_refused() -> None:
    with pytest.raises(ValueError, match="straddles"):
        ce.box_in_sphere_moments(np.zeros((1, 3)), 1.0, RADIUS, 1)
    with pytest.raises(ValueError, match="even"):
        ce.sphere_elements(RADIUS, 5, 4)
    with pytest.raises(ValueError, match="even"):
        ce.sphere_elements(RADIUS, 4, 3)


@pytest.mark.parametrize("degree", [0, 1])
def test_the_basis_is_orthonormal_on_every_part(degree: int) -> None:
    e = ce.sphere_elements(RADIUS, 8, 2)
    w = ce.orthonormal(e, degree)
    n = w.shape[1]
    gram = np.einsum("iab,ibc,idc->iad", w, e.moments[:, ce._sums(n, n)], w) * (2.0 * e.h) ** 3
    kept = np.abs(w).max(axis=2) > 0.0
    assert kept.mean() > 0.95
    np.testing.assert_allclose(gram, np.einsum("ia,ab->iab", kept, np.eye(n)), atol=1e-4)


def test_the_projections_hold_what_they_should() -> None:
    """In a whole cell chi p_a is a polynomial and nothing is lost; in a cut one the loss is positive and falls."""
    e = ce.sphere_elements(RADIUS, 4, 4)
    w = ce.orthonormal(e, 1)
    b = ce.cell_projection(e, w, 10)
    whole = np.setdiff1d(np.arange(len(w)), e.cut)[0]
    xi = np.random.default_rng(3).uniform(-1.0, 1.0, (20, 3))
    want = w[whole] @ np.vstack([np.ones(20), xi.T])
    np.testing.assert_allclose(b[whole] @ contrast_values(xi), want, atol=1e-12 * np.abs(want).max())
    rows = np.arange(len(e.cut))
    lost = [
        ce.sub_missing(e, w, ce.sub_projection(e, w, sub), sub, rows).sum(axis=1) for sub in e.sub_moments
    ]
    fine, coarse = (np.linalg.eigvalsh(m) for m in lost)
    assert fine.min() > -1e-6
    assert fine.max() < 1.0
    assert np.trace(lost[0].sum(axis=0)) < 0.7 * np.trace(lost[1].sum(axis=0))


def test_the_wave_moments_against_quadrature() -> None:
    e = ce.sphere_elements(RADIUS, 4, 2)
    w = ce.orthonormal(e, 1)
    k = OMEGA / REF.beta * 4.0 * np.array([0.6, 0.0, 0.8])
    got = ce.wave_moments(e, w, k)
    whole = np.setdiff1d(np.arange(len(w)), e.cut)[0]
    x, wt = np.polynomial.legendre.leggauss(8)
    xi = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    weight = np.einsum("i,j,k->ijk", wt, wt, wt).ravel() * e.h**3
    p = w[whole] @ np.vstack([np.ones(len(xi)), xi.T])
    want = p @ (weight * np.exp(1j * (e.centres[whole] + e.h * xi) @ k))
    np.testing.assert_allclose(got[whole], want, atol=1e-7 * np.abs(want).max())


def _direct_block(e: ce.Elements, w: np.ndarray, i: int, j: int, level: int) -> np.ndarray:
    """K_ij summed sub-cell by sub-cell, (n, n, 9, 9)."""
    a = ce.sub_projection(e, w, e.sub_moments[level])
    s = a.shape[-1]
    where = {int(c): k + 1 for k, c in enumerate(e.cut)}
    fine = fft.canonical_blocks(3 * s, e.h / s, OMEGA, REF, 10, 4)
    o = e.grid_idx[i] - e.grid_idx[j]
    cells = np.array(list(itertools.product(range(s), repeat=3)))
    out = 0.0
    left, right = a[where.get(i, 0)], a[where.get(j, 0)]
    for m in cells:
        blocks = ce._blocks_at(s * o + m - cells, fine, 4)
        out = out + np.einsum(
            "ac,qbd,qcdkl->abkl", left[:, :, *m], right[:, :, *cells.T].transpose(2, 0, 1), blocks
        )
    return np.asarray(out)


@pytest.mark.slow
@pytest.mark.parametrize("degree", [0, 1])
def test_near_blocks_equal_the_direct_sum_over_sub_cells(degree: int) -> None:
    """Pairs that touch and pairs that do not, given and mirrored by reciprocity."""
    e = ce.sphere_elements(RADIUS, 4, 4)
    w = ce.orthonormal(e, degree)
    n_far = (4, 10)[degree]
    b = ce.cell_projection(e, w, n_far)
    canonical = fft.canonical_blocks(4, e.h, OMEGA, REF, 10, 10)
    ci, cj, near = ce.near_blocks(e, w, b, canonical, OMEGA, REF, 2, np.complex128)
    far = np.abs(e.grid_idx[ci] - e.grid_idx[cj]).max(axis=1)
    rng = np.random.default_rng(5)
    chosen = [k for ring in (1, 2) for k in rng.choice(np.flatnonzero(far == ring), 3, replace=False)]
    to_q = field_in_monomials(10)[:n_far, :n_far]
    for k in chosen:
        i, j = int(ci[k]), int(cj[k])
        o = e.grid_idx[i] - e.grid_idx[j]
        block = fft._transform(ce._permutation(tuple(o)), canonical[tuple(sorted(abs(o))[::-1])])
        block = np.einsum("bm,amkl->abkl", to_q, block[:n_far, :n_far])
        want = _direct_block(e, w, i, j, int(far[k] > 1))
        want = want - np.einsum("aq,br,qrkl->abkl", b[i], b[j], block)
        got = near[k].transpose(0, 2, 1, 3)
        for kl in ((slice(0, 3), slice(0, 3)), (slice(3, 9), slice(3, 9)), (slice(0, 3), slice(3, 9))):
            np.testing.assert_allclose(
                got[:, :, *kl], want[:, :, *kl], atol=1e-8 * np.abs(want[:, :, *kl]).max()
            )


def test_the_linear_surface_term_against_a_drawn_plane() -> None:
    """The residue of a slab with faces at 45 degrees after a projection on linear functions, by FFT on a fine grid."""
    cells, m = 37, 48
    size = cells * m
    y, z = np.meshgrid((np.arange(size) + 0.5) / size, (np.arange(size) + 0.5) / size, indexing="ij")
    chi = (((y + z + 0.123 / cells) % 1.0) < 0.5).astype(float)
    x = (np.arange(m) + 0.5) / m * 2.0 - 1.0
    x /= np.sqrt((x**2).mean())
    v = chi.reshape(cells, m, cells, m)
    held = np.einsum("ijkl->ik", v)[:, None, :, None] / m**2 * np.ones_like(v)
    held += np.einsum("ijkl,j->ik", v, x)[:, None, :, None] / m**2 * x[None, :, None, None]
    held += np.einsum("ijkl,l->ik", v, x)[:, None, :, None] / m**2 * x[None, None, None, :]
    k = np.fft.fftfreq(size)
    ky, kz = np.meshgrid(k, k, indexing="ij")
    square = ky**2 + kz**2
    square[0, 0] = 1.0
    power = np.abs(np.fft.fft2(chi)) ** 2 - np.abs(np.fft.fft2(held.reshape(size, size))) ** 2
    power[0, 0] = 0.0
    want = (power * ky * kz / square).sum() / power.sum()
    second, fourth = cc._oblique_rule((0.0, float(np.sqrt(0.5)), float(np.sqrt(0.5))), degree=1)
    assert np.trace(second) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(np.einsum("ijkk->ij", fourth), second, atol=1e-9)
    assert second[1, 2] == pytest.approx(want, abs=2e-3)


@FORTRAN
@pytest.mark.parametrize("degree", [0, 1])
def test_the_product_against_a_dense_matrix(degree: int) -> None:
    """The FFT over the grid plus the stored blocks, on random sources."""
    e = ce.sphere_elements(RADIUS, 4, 2)
    system = ce.ElementSystem(e, OMEGA, REF, degree, 1)
    n, n_far, count = system.n, system.n_far, len(e.centres)
    canonical = fft.canonical_blocks(4, e.h, OMEGA, REF, 10, 10)
    pairs = (e.grid_idx[:, None] - e.grid_idx[None]).reshape(-1, 3)
    blocks = ce._blocks_at(pairs, canonical, n_far).reshape(count, count, n_far, n_far, 9, 9)
    rng = np.random.default_rng(2)
    source = rng.normal(size=(count, n, 9)) + 1j * rng.normal(size=(count, n, 9))
    held = np.einsum("jbm,jbk->jmk", system.to_monomials, source)
    want = np.einsum("iaq,ijqmkl,jml->iak", system.projection, blocks, held, optimize=True)
    want = want + (system.near @ source.ravel()).reshape(want.shape)
    got = system.field(source)
    size = np.abs(want).max(axis=(0, 1))
    np.testing.assert_allclose(got / size, want / size, atol=1e-9)


@FORTRAN
def test_linear_cells_beat_constant_ones_and_slivers_do_no_harm() -> None:
    """The solve converges in a few products, and one more degree lowers what the equation leaves by far."""
    e = ce.sphere_elements(RADIUS, 4, 2)
    dirs, r = np.array([[1.0, 0.0, 0.0], [0.3, -0.5, 0.7]]), 1e8
    fields = {}
    contrast = MaterialContrast(Dlambda=2.0e9, Dmu=1.0e9, Drho=100.0)
    for n, degree in ((4, 0), (4, 1), (8, 1)):
        parts = e if n == 4 else ce.sphere_elements(RADIUS, n, 2)
        res = ce.ElementSystem(parts, OMEGA, REF, degree, 1, np.complex64).solve(contrast, AXIS, AXIS, "P")
        assert res.timings["products"] < 25
        fields[n, degree] = ce.element_far_field(res, dirs, r)
    coarse, linear = (np.abs(fields[4, p] - fields[8, 1]).max() for p in (0, 1))
    assert linear < 0.1 * coarse


def test_a_degree_beyond_one_is_refused() -> None:
    with pytest.raises(ValueError, match="degree"):
        ce.ElementSystem(ce.sphere_elements(RADIUS, 2, 2), OMEGA, REF, 2, 1)


def test_every_offset_is_reached_from_its_canonical_one() -> None:
    for offset in ((0, 0, 0), (1, -2, 0), (-1, -1, 2), (0, 0, -2), (2, 1, -1)):
        key = np.array(sorted((abs(o) for o in offset), reverse=True), dtype=float)
        np.testing.assert_array_equal(ce._permutation(offset) @ key, offset)


def test_the_contrast_operator_is_the_cut_cells_own() -> None:
    want = cc.cut_cell_contrasts(np.ones(1), AXIS[None], CONTRAST, REF, OMEGA, "arithmetic")[0, 0]
    np.testing.assert_allclose(ce.contrast_matrix(CONTRAST, OMEGA), want, atol=1e-12 * np.abs(want).max())


@pytest.mark.slow
@FORTRAN
@pytest.mark.parametrize("degree", [0, 1])
def test_a_uniformly_polarised_sphere_has_the_strain_of_eshelby(degree: int) -> None:
    """The static mean strain of a sphere under a uniform stress source, whose exact value is known."""
    e = ce.sphere_elements(RADIUS, 8, 4)
    system = ce.ElementSystem(e, 1e-3 * REF.beta / RADIUS, REF, degree, 2, np.complex64)
    one = ce.wave_moments(e, system.basis, np.zeros(3)).real
    bulk = REF.lam + 2.0 * REF.mu / 3.0
    beta = 6.0 * (bulk + 2.0 * REF.mu) / (5.0 * (3.0 * bulk + 4.0 * REF.mu))
    for source, want in (
        ([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], -np.ones(3) / (3.0 * bulk + 4.0 * REF.mu)),
        ([1.0, -1.0, 0.0, 0.0, 0.0, 0.0], -beta / (2.0 * REF.mu) * np.array([1.0, -1.0, 0.0])),
    ):
        field = system.field(one[..., None] * np.array([0.0, 0.0, 0.0, *source], dtype=complex))
        strain = np.einsum("ia,iak->k", one, field).real[3:6] / e.volumes.sum()
        np.testing.assert_allclose(strain, want, atol=5e-4 * np.abs(want).max())


@pytest.mark.parametrize("degree", [0, 1])
def test_the_surface_term_takes_the_normal_of_each_sub_cell(degree: int) -> None:
    """Against the sum over sub-cells written out, with the rule itself in place of its table."""
    e = ce.sphere_elements(RADIUS, 4, 2)
    w = ce.orthonormal(e, degree)
    a = ce.sub_projection(e, w, e.sub_moments[0])
    got = ce.surface_term(e, w, a, e.sub_moments[0], REF)
    c0 = cc.isotropic_stiffness(REF.lam, REF.mu)
    k = int(np.argmin(np.abs(e.moments[e.cut, 0] - 0.5)))
    r = ce.sub_missing(e, w, a, e.sub_moments[0], np.array([k]))[0]
    want = np.zeros_like(got[k])
    for part, at in zip(r, e.centres[e.cut[k]] + e.h * ce._sub_centres(2), strict=True):
        if np.abs(part).max() > 0.0:
            g = cc._ROW_WEIGHTS[:, None] * cc.to_voigt(cc.oblique_operator(c0, at, degree=1))
            want[:, 3:, :, 3:] -= np.einsum("ab,kl->akbl", part, g)
    np.testing.assert_allclose(got[k], want, atol=2e-4 * np.abs(want).max())


@pytest.mark.slow
@FORTRAN
def test_more_sub_cells_do_not_stall_on_the_turning_of_the_surface() -> None:
    """Four cells across, every pair exact: one normal for a whole cell left 8.4e-4 of the static strain here."""
    e = ce.sphere_elements(RADIUS, 4, 4)
    system = ce.ElementSystem(e, 1e-3 * REF.beta / RADIUS, REF, 1, 3, np.complex64)
    one = ce.wave_moments(e, system.basis, np.zeros(3)).real
    bulk = REF.lam + 2.0 * REF.mu / 3.0
    beta = 6.0 * (bulk + 2.0 * REF.mu) / (5.0 * (3.0 * bulk + 4.0 * REF.mu))
    field = system.field(one[..., None] * np.array([0, 0, 0, 1.0, -1.0, 0, 0, 0, 0], dtype=complex))
    strain = np.einsum("ia,iak->k", one, field).real[3] / e.volumes.sum()
    assert strain == pytest.approx(-beta / (2.0 * REF.mu), rel=3e-5)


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


def stored(degree: int, ka: float, scale: float, reach: int, s: int) -> dict[int, dict]:
    rows = json.loads((SCRIPTS / "measure_cut_element_sphere.json").read_text())["rows"]
    want = (degree, ka, scale, reach, s)
    names = ("degree", "ka_s", "contrast_scale", "reach", "s")
    return {r["across"]: r for r in rows if tuple(r[k] for k in names) == want}


@pytest.mark.parametrize("ka", [0.5, 2.0])
@pytest.mark.parametrize("scale", [1.0, 8.0])
def test_the_stored_sphere_with_constant_fields_has_order_two(ka: float, scale: float) -> None:
    """And lies below the best of the averaged media on every grid."""
    constant = stored(0, ka, scale, 2, 4)
    assert sorted(constant) == [4, 8, 16, 32, 64]
    assert np.log2(constant[16]["error"] / constant[64]["error"]) / 2.0 == pytest.approx(2.0, abs=0.12)
    cases = json.loads((SCRIPTS / "measure_cut_cell_sphere.json").read_text())["cases"]
    case = next(c for c in cases if (c["ka_s"], c["contrast_scale"]) == (ka, scale))
    for row in case["rules"]["oblique"]["rows"]:
        assert constant[row["across"]]["error"] < row["error"] / 3.0


@pytest.mark.parametrize("scale", [1.0, 8.0])
def test_the_stored_sphere_with_linear_fields_has_order_four_to_a_floor(scale: float) -> None:
    """Fourth order at the higher frequency; at the lower one the error is under 2e-7 from 8 cells across."""
    high, low = stored(1, 2.0, scale, 3, 8), stored(1, 0.5, scale, 3, 8)
    assert sorted(high) == sorted(low) == [4, 8, 16]
    assert np.log2(high[4]["error"] / high[8]["error"]) == pytest.approx(4.0, abs=0.1)
    assert np.log2(high[8]["error"] / high[16]["error"]) == pytest.approx(4.0, abs=0.3)
    assert low[4]["error"] < 1e-6
    assert max(low[8]["error"], low[16]["error"]) < 2e-7
    for ka, linear in ((2.0, high), (0.5, low)):
        assert linear[8]["error"] < stored(0, ka, scale, 2, 4)[8]["error"] / 400.0


def test_the_stored_floor_falls_with_the_sub_cells_and_the_reach() -> None:
    """At fixed ones the linear scheme's error beyond first order in the contrast is itself of first order."""
    by_s = [stored(1, 0.5, 8.0, 2, s) for s in (4, 8, 16)]
    assert np.log2(by_s[0][8]["rest"] / by_s[0][16]["rest"]) == pytest.approx(1.0, abs=0.15)
    assert by_s[0][16]["error"] > 2.0 * by_s[1][16]["error"] > 2.0 * by_s[2][16]["error"]
    by_reach = [stored(1, 0.5, 8.0, m, 8)[8]["error"] for m in (2, 3, 4)]
    assert by_reach[0] > 2.0 * by_reach[1] > 2.0 * by_reach[2]
    for scale in (1.0, 8.0):  # constant fields do not see it
        coarse, fine = stored(0, 0.5, scale, 2, 4), stored(0, 0.5, scale, 2, 8)
        assert fine[64]["error"] == pytest.approx(coarse[64]["error"], rel=0.05)


def test_the_stored_check_by_the_fine_grid_agrees() -> None:
    """The split product against every pair over its exact shape: they differ by under a fiftieth of the error."""
    rows = json.loads((SCRIPTS / "check_cut_element_by_fine_grid.json").read_text())["rows"]
    assert [(r["ka_s"], r["across"]) for r in rows] == [(0.5, 4), (0.5, 8), (2.0, 8)]
    for row in rows:
        assert row["difference"] < 0.02 * row["error_split"]


def test_the_stored_static_check_is_eshelbys() -> None:
    rows = json.loads((SCRIPTS / "check_cut_element_static.json").read_text())["rows"]
    best = [r for r in rows if r["across"] == 8 and r["s"] == 4]
    assert [r["degree"] for r in best] == [0, 1]
    for r in best:
        assert max(abs(r[k]) for k in ("isotropic", "shear_along_axes", "shear_across_axes")) < 2e-4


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
        assert np.isfinite([r["linear"] for r in rows]).tolist() == [True, True, True, False, False]
        drawn = (plot.FIGURES / f"data_cutcell_ka{ka:g}_scale{scale:g}.dat").read_text().splitlines()
        assert drawn[0].split() == list(rows[0])
        got = np.array([line.split() for line in drawn[1:]], dtype=float)
        np.testing.assert_allclose(got, [list(r.values()) for r in rows], rtol=1e-5)
