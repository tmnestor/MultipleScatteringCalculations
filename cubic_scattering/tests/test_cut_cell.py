"""The medium of a cut cell: the laminate against Backus's constants, and the package's conventions."""

import json
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel import cut_cell as cc
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft
from cubic_scattering.graded_voxel.site import contrast_operator
from cubic_scattering.sphere_scattering import _plane_wave_strain_voigt

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
CONTRAST = MaterialContrast(Dlambda=2.0e10, Dmu=1.5e10, Drho=300.0)
C0 = cc.isotropic_stiffness(REF.lam, REF.mu)
C1 = cc.isotropic_stiffness(REF.lam + CONTRAST.Dlambda, REF.mu + CONTRAST.Dmu)


def rotation(seed: int) -> np.ndarray:
    """A proper rotation in general position."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def turn(c: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", q, q, q, q, c)


def test_the_laminate_has_backus_constants() -> None:
    """Layers normal to axis 0, by the averages of Backus (1962)."""
    f = 0.3
    lam = np.array([REF.lam + CONTRAST.Dlambda, REF.lam])
    mu = np.array([REF.mu + CONTRAST.Dmu, REF.mu])
    w = np.array([f, 1.0 - f])
    m = lam + 2.0 * mu
    c33 = 1.0 / (w @ (1.0 / m))
    c13 = (w @ (lam / m)) * c33
    c11 = w @ (4.0 * mu * (lam + mu) / m) + (w @ (lam / m)) ** 2 * c33
    c44, c66 = 1.0 / (w @ (1.0 / mu)), w @ mu
    want = np.zeros((6, 6))
    want[0, 0], want[1, 1], want[2, 2] = c33, c11, c11
    want[0, 1] = want[0, 2] = want[1, 0] = want[2, 0] = c13
    want[1, 2] = want[2, 1] = c11 - 2.0 * c66
    want[3, 3], want[4, 4], want[5, 5] = c66, c44, c44
    got = cc.to_voigt(cc.cut_cell_stiffness(C1, C0, f, "laminate", np.array([1.0, 0.0, 0.0])))
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13 * float(c33))


def test_the_laminate_turns_with_its_normal() -> None:
    q, n = rotation(3), np.array([0.2, -0.5, 0.8])
    a = turn(cc.cut_cell_stiffness(C1, C0, 0.4, "laminate", n), q)
    b = cc.cut_cell_stiffness(C1, C0, 0.4, "laminate", q @ n)
    np.testing.assert_allclose(a, b, atol=1e-13 * np.abs(a).max())


def test_the_oblique_rule_is_the_laminate_for_a_plane_along_the_grid() -> None:
    for axis in np.eye(3):
        a = cc.cut_cell_stiffness(C1, C0, 0.4, "oblique", axis)
        b = cc.cut_cell_stiffness(C1, C0, 0.4, "laminate", axis)
        np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(C1 - C0).max())


def test_the_oblique_weights_sum_to_one_and_are_converged() -> None:
    # 1e-9: the rounding of a sum of a million terms, which changes with the number of threads
    for n in ((0.0, 0.6, 0.8), (0.3, 0.5, float(np.sqrt(0.66))), (1 / np.sqrt(3),) * 3):
        second, fourth = cc._oblique_rule(n)
        assert np.trace(second) == pytest.approx(1.0, abs=1e-9)
        np.testing.assert_allclose(np.einsum("ijkk->ij", fourth), second, atol=1e-9)
        finer, finer4 = cc._oblique_rule(n, m_max=10, u_max=80.0)
        np.testing.assert_allclose(second, finer, atol=2e-3)
        np.testing.assert_allclose(fourth, finer4, atol=2e-3)


def test_the_oblique_operator_follows_the_symmetry_of_the_cube() -> None:
    n, q = np.array([0.3, -0.5, 0.8]), np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        cc.oblique_operator(C0, q @ n), turn(cc.oblique_operator(C0, n), q), atol=1e-13 / REF.mu
    )


@pytest.mark.parametrize("slope", [(1, 1), (1, 2)])
def test_the_oblique_weights_against_a_drawn_plane(slope: tuple[int, int]) -> None:
    """The second moment of the directions, by brute force: a slab with slanted faces drawn on a fine grid, its
    cell means, and the difference of the two power spectra, with no use of the formula."""
    cells, fine = 48, 24
    size = cells * fine
    x, y = np.meshgrid(*(((np.arange(size) + 0.5) / fine,) * 2), indexing="ij")
    second, total = np.zeros((2, 2)), 0.0
    k = np.fft.fftfreq(size)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = np.where(kx**2 + ky**2 == 0.0, 1.0, kx**2 + ky**2)
    for shift in np.linspace(0.0, 1.0, 5, endpoint=False):  # periodic: the phase runs over whole periods
        chi = (np.mod(slope[0] * x + slope[1] * y + shift, 16.0) < 8.37).astype(float)
        means = chi.reshape(cells, fine, cells, fine).mean(axis=(1, 3))
        held = np.repeat(np.repeat(means, fine, axis=0), fine, axis=1)
        power = np.abs(np.fft.fft2(chi)) ** 2 - np.abs(np.fft.fft2(held)) ** 2
        power[0, 0] = 0.0
        total += power.sum()
        second += np.array([[(power * a * b / k2).sum() for b in (kx, ky)] for a in (kx, ky)])
    n = np.array([0.0, *slope]) / np.hypot(*slope)
    want = cc._oblique_rule(tuple(n))[0][1:, 1:]
    np.testing.assert_allclose(second / total, want, atol=0.02)


def test_the_directional_rule_is_isotropic_and_between_the_bounds() -> None:
    a = cc.cut_cell_stiffness(C1, C0, 0.4, "directional", np.zeros(3))
    np.testing.assert_allclose(turn(a, rotation(5)), a, atol=1e-13 * np.abs(a).max())
    mean = cc.cut_cell_stiffness(C1, C0, 0.4, "arithmetic", np.zeros(3))
    assert np.linalg.eigvalsh(cc.to_voigt(mean - a)).min() > 0.0  # below Voigt's bound
    assert np.linalg.eigvalsh(cc.to_voigt(a - C0)).min() > 0.0


@pytest.mark.parametrize("rule", cc.RULES)
def test_whole_and_empty_cells_and_the_first_order(rule: str) -> None:
    n = np.array([0.0, 0.6, 0.8])
    np.testing.assert_array_equal(cc.cut_cell_stiffness(C1, C0, 1.0, rule, n), C1)
    np.testing.assert_array_equal(cc.cut_cell_stiffness(C1, C0, 0.0, rule, n), C0)
    # the rules differ from the arithmetic mean at second order in the contrast
    gaps = []
    for eps in (1e-2, 1e-3):
        c = C0 + eps * (C1 - C0)
        mean = cc.cut_cell_stiffness(c, C0, 0.4, "arithmetic", n)
        gaps.append(np.abs(cc.cut_cell_stiffness(c, C0, 0.4, rule, n) - mean).max())
    if rule != "arithmetic":
        assert gaps[0] / gaps[1] == pytest.approx(100.0, rel=0.02)


def test_the_operator_is_the_packages_for_an_isotropic_medium() -> None:
    omega = 7.0
    got = cc.cut_cell_contrasts(np.array([0.25]), np.zeros((1, 3)), CONTRAST, REF, omega, "arithmetic")
    want = 0.25 * contrast_operator(CONTRAST.Dlambda, CONTRAST.Dmu, CONTRAST.Drho, omega)
    np.testing.assert_allclose(got[0, 0], want, rtol=1e-13, atol=1e-4)
    assert not got[0, 1:].any()


def test_the_operator_gives_the_stress_of_an_anisotropic_medium() -> None:
    """The convention of the shear rows, where stretch and shear couple: against sigma = c : eps."""
    n = np.array([0.3, 0.5, 0.8])
    op = cc.cut_cell_contrasts(np.array([0.4]), n[None], CONTRAST, REF, 1.0, "laminate")[0, 0]
    k_hat, pol = np.array([0.6, 0.0, 0.8]), np.array([0.1, 0.7, -0.4])
    eps = 0.5j * 2.0 * (np.outer(k_hat, pol) + np.outer(pol, k_hat))
    dc = cc.cut_cell_stiffness(C1, C0, 0.4, "laminate", n) - C0
    sigma = np.einsum("ijkl,kl->ij", dc, eps)
    want = [sigma[i, j] * (1.0 if i == j else 2.0) for i, j in cc.VOIGT_PAIRS]
    got = op[3:, 3:] @ _plane_wave_strain_voigt(k_hat, pol, 2.0)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_bad_arguments_are_refused() -> None:
    with pytest.raises(ValueError, match="rule must be one of"):
        cc.cut_cell_stiffness(C1, C0, 0.5, "harmonic", np.ones(3))
    with pytest.raises(ValueError, match="fraction must lie"):
        cc.cut_cell_stiffness(C1, C0, 1.5, "laminate", np.ones(3))


def test_the_solver_takes_the_cells_contrasts_as_given() -> None:
    """The projection's own contrasts, passed in, give the solver's own answer."""
    x = np.array([1.0, 0.0, 0.0])

    def solve(cell_delta=None):
        return solve_graded_sphere_fft(
            300.0,
            10.0,
            REF,
            CONTRAST,
            2,
            lambda _p: 1.0,
            x,
            x,
            "P",
            p=0,
            r=0,
            cell_delta=cell_delta,
        )

    own = solve()
    given = solve(
        lambda c, _h: cc.cut_cell_contrasts(
            np.ones(len(c)), np.ones((len(c), 3)), CONTRAST, REF, 300.0, "laminate"
        )
    )
    np.testing.assert_allclose(given.psi, own.psi, atol=1e-10 * np.abs(own.psi).max())


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_the_stored_sphere_says_first_order_with_a_smaller_constant() -> None:
    """What the review reports of ``measure_cut_cell_sphere.json``, and its control.

    The oblique rule's surface error is of first order too where the grids reach it (k_S a = 0.5); at k_S a = 2 its
    second-order part still hides the first at 64 across.
    """
    cases = json.loads((SCRIPTS / "measure_cut_cell_sphere.json").read_text())["cases"]
    assert [(c["ka_s"], c["contrast_scale"]) for c in cases] == [
        (0.5, 0.1),
        (0.5, 1.0),
        (0.5, 8.0),
        (2.0, 1.0),
        (2.0, 8.0),
    ]
    controls = 0
    for case in cases[1:]:
        rows = {rule: case["rules"][rule]["rows"] for rule in cc.RULES}
        assert [r["across"] for r in rows["laminate"]] == [4, 8, 16, 32, 64]
        for rule in ("arithmetic", "laminate", "directional"):
            assert case["rules"][rule]["rest_orders"][-1] == pytest.approx(1.0, abs=0.07)
        if case["ka_s"] == 0.5:
            assert 0.7 < case["rules"]["oblique"]["rest_orders"][-1] < 1.0
        assert rows["oblique"][-1]["rest"] < rows["laminate"][-1]["rest"] / 2.0
        gain = rows["arithmetic"][-1]["rest"] / rows["laminate"][-1]["rest"]
        assert 7.0 < gain < 10.0
        for row in rows["arithmetic"]:
            if "against_stored" in row:
                controls += 1
                assert row["against_stored"] < 1e-11
    assert controls >= 10


def test_a_layered_product_grows_slower_than_the_number_of_planes() -> None:
    """The timings of ``measure_interface_matrix_free_scaling.py --planes``."""
    lines = (SCRIPTS / "data/interface_matrix_free_planes.jsonl").read_text().splitlines()
    rows = {r["L"]: r for r in map(json.loads, lines)}
    assert rows[4]["nodes_march"] == 0 < rows[8]["nodes_march"] == rows[32]["nodes_march"]
    assert rows[32]["product_s"] / rows[8]["product_s"] < 4.0
    assert all(r["peak_GB"] < 10.0 for r in rows.values())


def test_the_table_of_the_rule_is_the_rule() -> None:
    """At a node, between nodes and in every octant and order of the axes."""
    normals = np.array([[0.25, 0.5, 1.0], [0.3, -0.9, 0.05], [-0.7, 0.03, -0.02], [0.41, 0.77, -0.66]])
    second, fourth = cc.oblique_moments(3.0 * normals)
    for k, normal in enumerate(normals):
        want = cc.oblique_operator(C0, normal, degree=1)
        got = cc.operator_from_moments(second[k], fourth[k], REF.lam, REF.mu)
        np.testing.assert_allclose(got, want, atol=2e-4 * np.abs(want).max())
