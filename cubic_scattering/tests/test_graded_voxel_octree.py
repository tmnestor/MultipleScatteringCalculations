"""Cells of different sizes: coupling blocks on an octree, by the two-scale relation."""

import itertools

import numpy as np
import pytest

from cubic_scattering import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel.basis import (
    SOURCE_EXPONENTS,
    contrast_values,
    monomials,
    source_exponents,
)
from cubic_scattering.graded_voxel.blocks import coupling_block
from cubic_scattering.graded_voxel.farfield import graded_far_field
from cubic_scattering.graded_voxel.kernel import kernel_9x9
from cubic_scattering.graded_voxel.octree import (
    TreeBlocks,
    adapt_leaves,
    born_octree,
    born_series_octree,
    born_wave_factor,
    field_reexpansion,
    leaf_energies,
    octree_block,
    octree_far_field,
    refine_leaves,
    solve_graded_octree,
    source_reexpansion,
    uniform_leaves,
)
from cubic_scattering.graded_voxel.solver import solve_graded_sphere

REF = ReferenceMedium(5000.0, 3000.0, 2500.0)
OMEGA, H = 150.0, 1.25


def test_field_reexpansion_reproduces_the_parent_functions_on_a_descendant():
    rng = np.random.default_rng(0)
    xi = rng.uniform(-1, 1, (40, 3))
    for scale, shift in ((0.5, (0.5, -0.5, 0.5)), (0.25, (-0.75, 0.25, 0.75))):
        for n in (4, 10):
            c = field_reexpansion(n, scale, shift)
            parent = contrast_values(scale * xi + np.array(shift))[:n]
            np.testing.assert_allclose(c @ contrast_values(xi)[:n], parent, rtol=1e-12, atol=1e-13)


def test_source_reexpansion_reproduces_the_parent_monomials_on_a_descendant():
    rng = np.random.default_rng(1)
    xi = rng.uniform(-1, 1, (40, 3))
    for n in (10, 20, 35):
        exps = source_exponents(n)
        d = source_reexpansion(n, 0.5, (-0.5, 0.5, 0.5))
        parent = monomials(exps, 0.5 * xi + np.array([-0.5, 0.5, 0.5]))
        np.testing.assert_allclose(d @ monomials(exps, xi), parent, rtol=1e-12, atol=1e-13)


def _cell_rule(n):
    x, w = np.polynomial.legendre.leggauss(n)
    xi = np.stack([g.ravel() for g in np.meshgrid(x, x, x, indexing="ij")], axis=1)
    return xi, (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()


def _gauss_block(c_t, h_t, c_s, h_s, n_test, n_source, n=8):
    """Six-dimensional Gauss quadrature of the block between two separated boxes; the larger box gets the
    higher order (n per axis on the smaller, n scaled by the size ratio on the larger)."""
    big = max(h_t, h_s)
    xt, wt = _cell_rule(round(n * h_t / min(h_t, h_s)) if h_t == big and h_t != h_s else n)
    xs, ws = _cell_rule(round(n * h_s / min(h_t, h_s)) if h_s == big and h_t != h_s else n)
    sep = (np.asarray(c_t) + h_t * xt)[:, None, :] - (np.asarray(c_s) + h_s * xs)[None, :, :]
    p = kernel_9x9(sep.reshape(-1, 3), OMEGA, REF).reshape(len(xt), len(xs), 81)
    lt = contrast_values(xt)[:n_test] * wt
    ls = monomials(source_exponents(n_source), xs) * ws
    out = np.einsum("ap,pqz,cq->acz", lt, p, ls) * h_t**3 * h_s**3
    return out.reshape(n_test, n_source, 9, 9)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("h_t", "c_s", "h_s"),
    [
        (2 * H, (7 * H, H, -H), H),  # a large field cell, a small source cell
        (H, (7 * H, 3 * H, -H), 2 * H),  # a small field cell, a large source cell
        (4 * H, (9 * H, -3 * H, H), H),  # two levels apart
    ],
)
def test_unequal_cells_match_six_dimensional_quadrature(h_t, c_s, h_s):
    c_t = (0.0, 0.0, 0.0)
    got = octree_block(c_t, h_t, c_s, h_s, OMEGA, REF)
    want = _gauss_block(c_t, h_t, c_s, h_s, 4, 10, n=6)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-9


@pytest.mark.slow
def test_unequal_cells_with_a_quadratic_field():
    c_t, h_t, c_s, h_s = (0.0, 0.0, 0.0), 2 * H, (7 * H, -H, H), H
    got = octree_block(c_t, h_t, c_s, h_s, OMEGA, REF, n_source=35, n_test=10)
    want = _gauss_block(c_t, h_t, c_s, h_s, 10, 35, n=7)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-9


def test_equal_cells_are_the_ordinary_block():
    got = octree_block((0.0, 0.0, 0.0), H, (2 * H, -4 * H, 0.0), H, OMEGA, REF)
    want = coupling_block((-1, 2, 0), H, OMEGA, REF)
    np.testing.assert_array_equal(got, want)


@pytest.mark.slow
def test_touching_unequal_cells_agree_with_one_more_level_of_subdivision():
    # a large cell and a small one sharing part of a face: no quadrature reference exists for the singular
    # integral, so the block is rebuilt from the cells' own children, a level finer on both sides
    c_t, h_t, c_s, h_s = np.zeros(3), 2 * H, np.array([3 * H, H, -H]), H
    got = octree_block(tuple(c_t), h_t, tuple(c_s), h_s, OMEGA, REF)
    acc = np.zeros_like(got)
    signs = list(itertools.product((-1, 1), repeat=3))
    for st in signs:
        ct_child = c_t + 0.5 * h_t * np.array(st)
        c_mat = field_reexpansion(4, 0.5, tuple(0.5 * v for v in st))
        for ss in signs:
            cs_child = c_s + 0.5 * h_s * np.array(ss)
            d_mat = source_reexpansion(10, 0.5, tuple(0.5 * v for v in ss))
            sub = octree_block(tuple(ct_child), h_t / 2, tuple(cs_child), h_s / 2, OMEGA, REF)
            acc += np.einsum("ab,bdij,cd->acij", c_mat, sub, d_mat)
    assert np.linalg.norm(acc - got) / np.linalg.norm(got) < 1e-8
    assert SOURCE_EXPONENTS[0] == (0, 0, 0)


def test_misaligned_cells_are_refused():
    with pytest.raises(ValueError, match="octree"):
        octree_block((0.0, 0.0, 0.0), 2 * H, (5.1 * H, 0.0, 0.0), H, OMEGA, REF)
    with pytest.raises(ValueError, match="power of two"):
        octree_block((0.0, 0.0, 0.0), 3 * H, (9 * H, 0.0, 0.0), H, OMEGA, REF)


CON = MaterialContrast(Dlambda=2.0e9, Dmu=1.0e9, Drho=100.0)
KHAT = np.array([1.0, 0.0, 0.0])
RADIUS = 10.0


def _profile(pos):
    return 1.0 - 0.004 * float(pos @ pos)


@pytest.mark.slow
def test_uniform_leaves_are_the_uniform_grid():
    centres, hs = uniform_leaves(RADIUS, 4)
    ref = solve_graded_sphere(OMEGA, RADIUS, REF, CON, 4, _profile, KHAT, KHAT, "P")
    np.testing.assert_allclose(centres, ref.centres, atol=1e-13)
    assert np.all(hs == ref.h)


def test_refining_every_leaf_gives_the_finer_uniform_grid():
    c2, h2 = uniform_leaves(RADIUS, 2)
    c4, h4 = refine_leaves(c2, h2, np.ones(len(c2), dtype=bool))
    want, hw = uniform_leaves(RADIUS, 4)
    assert len(c4) == 8 * len(c2) and np.all(h4 == hw[0])
    key = lambda a: sorted(map(tuple, np.round(a, 9)))  # noqa: E731
    assert key(c4) == key(want)


@pytest.mark.slow
@pytest.mark.parametrize(("p", "r"), [(0, 0), (1, 1)])
def test_octree_solver_on_a_uniform_tree_equals_the_uniform_solver(p, r):
    centres, hs = uniform_leaves(RADIUS, 3)
    oct_res = solve_graded_octree(OMEGA, REF, CON, centres, hs, _profile, KHAT, KHAT, "P", p=p, r=r)
    ref = solve_graded_sphere(OMEGA, RADIUS, REF, CON, 3, _profile, KHAT, KHAT, "P", p=p, r=r)
    assert np.linalg.norm(oct_res.psi - ref.psi) / np.linalg.norm(ref.psi) < 1e-11
    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]])
    got = octree_far_field(oct_res, dirs, 1e9)
    want = graded_far_field(ref, dirs, 1e9, KHAT, KHAT, "P")
    for g, w in zip(got, want, strict=True):
        assert np.abs(g - w).max() / np.abs(w).max() < 1e-11


@pytest.mark.slow
def test_a_mixed_tree_is_closer_to_the_fine_grid_than_the_coarse_grid_is():
    # refine every second leaf of the coarse grid: leaves of two sizes in one system
    c2, h2 = uniform_leaves(RADIUS, 2)
    flag = np.arange(len(c2)) % 2 == 1
    cm, hm = refine_leaves(c2, h2, flag)
    assert len(np.unique(hm)) == 2
    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8], [0.0, 0.0, -1.0]])

    def field(c, h):
        res = solve_graded_octree(OMEGA, REF, CON, c, h, _profile, KHAT, KHAT, "P")
        up, us = octree_far_field(res, dirs, 1e9)
        return up + us

    coarse, mixed = field(c2, h2), field(cm, hm)
    fine = field(*uniform_leaves(RADIUS, 4))
    assert np.abs(mixed - fine).max() < np.abs(coarse - fine).max()


def test_leaf_energies_of_polynomial_profiles():
    centres = np.array([[1.0, -2.0, 0.5], [4.0, 0.0, 0.0]])
    hs = np.array([1.0, 0.5])

    def linear(pos):
        return 2.0 + 0.3 * pos[..., 0] - 0.2 * pos[..., 2]

    def quadratic(pos):
        return 1.0 + 0.1 * pos[..., 0] * pos[..., 1] + 0.05 * pos[..., 2] ** 2

    # a profile of the cell's own degree has no defect and no detail
    for prof, p in ((linear, 1), (quadratic, 2)):
        defect, detail, norm = leaf_energies(prof, centres, hs, p)
        assert np.all(defect < 1e-12 * norm) and np.all(detail < 1e-12 * norm)
    # a linear profile on a constant cell: defect = sum_i g_i^2 h^2 / 3 times the volume
    defect, detail, _ = leaf_energies(linear, centres, hs, 0)
    want = (0.3**2 + 0.2**2) * hs**2 / 3.0 * (2 * hs) ** 3
    np.testing.assert_allclose(defect, want, rtol=1e-10)
    # one refinement of a constant cell recovers three quarters of a linear profile's defect
    np.testing.assert_allclose(detail, 0.75 * want, rtol=1e-10)


def test_adapt_leaves_refines_where_the_profile_varies_and_drops_empty_leaves():
    centres, hs = uniform_leaves(RADIUS, 2)

    def step(pos):  # uniform inside radius 6, a ramp to zero at radius 8, zero beyond
        r = np.linalg.norm(pos, axis=-1)
        return np.clip((8.0 - r) / 2.0, 0.0, 1.0)

    c, h = adapt_leaves(step, centres, hs, p=1, tol=1e-4, h_min=RADIUS / 8)
    assert len(np.unique(h)) >= 2 and h.min() >= RADIUS / 8 - 1e-12
    # every surviving leaf carries some of the profile
    assert np.all(np.linalg.norm(c, axis=1) - np.sqrt(3.0) * h < 8.0)
    # and no leaf that could still be refined has a detail energy above the tolerance
    _, detail, norm = leaf_energies(step, c, h, 1, levels=2)
    assert np.all(detail[h > RADIUS / 8 + 1e-12] <= 1e-4 * norm.sum())
    # a uniform profile needs no refinement
    c0, h0 = adapt_leaves(lambda pos: np.ones(pos.shape[:-1]), centres, hs, p=0, tol=1e-6, h_min=RADIUS / 8)
    assert len(c0) == len(centres) and np.all(h0 == hs)


@pytest.mark.slow
def test_one_degree_per_leaf_equals_the_single_degree():
    centres, hs = uniform_leaves(RADIUS, 2)
    one = solve_graded_octree(OMEGA, REF, CON, centres, hs, _profile, KHAT, KHAT, "P", p=1, r=0)
    per = solve_graded_octree(
        OMEGA,
        REF,
        CON,
        centres,
        hs,
        _profile,
        KHAT,
        KHAT,
        "P",
        p=np.ones(len(hs), int),
        r=np.zeros(len(hs), int),
    )
    np.testing.assert_allclose(per.psi, one.psi, rtol=1e-13, atol=1e-30)
    ref = solve_graded_sphere(OMEGA, RADIUS, REF, CON, 2, _profile, KHAT, KHAT, "P", p=1, r=0)
    assert np.linalg.norm(one.psi - ref.psi) / np.linalg.norm(ref.psi) < 1e-11


@pytest.mark.slow
def test_leaves_of_different_field_degree_share_one_system():
    # constant contrast everywhere; a linear field in the large leaves, a constant field in the small ones
    c2, h2 = uniform_leaves(RADIUS, 2)
    cm, hm = refine_leaves(c2, h2, np.arange(len(c2)) % 2 == 1)
    p_leaf = np.where(hm > hm.min(), 1, 0)
    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8], [0.0, 0.0, -1.0]])

    def field(p):
        res = solve_graded_octree(OMEGA, REF, CON, cm, hm, _profile, KHAT, KHAT, "P", p=p, r=0)
        up, us = octree_far_field(res, dirs, 1e9)
        return res, up + us

    mixed, f_mixed = field(p_leaf)
    assert {len(x) for x in mixed.psi} == {4}  # stored on four functions; a constant leaf uses the first
    assert all(np.all(x[1:] == 0) for x, pl in zip(mixed.psi, p_leaf, strict=True) if pl == 0)
    _, f_const = field(0)
    _, f_lin = field(1)
    # raising the field degree in the large leaves moves the answer towards the all-linear one
    assert np.abs(f_mixed - f_lin).max() < np.abs(f_const - f_lin).max()


# ---------------------------------------------------------------- the wave term of a leaf's error
K_IN = np.array([0.031, -0.012, 0.02])
K_OUT = np.array([-0.05, 0.04, 0.011])


def test_wave_factor_of_a_constant_cell_has_the_closed_leading_term():
    # E_0 = -(k_in . k_out) d^2 / 12 to leading order, d = 2h
    h = 0.5
    lead = -(K_IN @ K_OUT) * (2 * h) ** 2 / 12
    assert born_wave_factor(K_IN, K_OUT, h, 0) - 1 == pytest.approx(lead, rel=2e-3)


@pytest.mark.parametrize("p", [0, 1, 2])
def test_wave_factor_falls_at_order_2p_plus_2(p):
    errs = [abs(born_wave_factor(K_IN, K_OUT, h, p) - 1) for h in (4.0, 2.0)]
    assert errs[0] / errs[1] == pytest.approx(4.0 ** (p + 1), rel=0.05)


def test_wave_factor_is_symmetric_and_exact_when_either_wave_is_uniform():
    for p in (0, 1, 2):
        assert born_wave_factor(K_IN, K_OUT, 3.0, p) == pytest.approx(born_wave_factor(K_OUT, K_IN, 3.0, p))
        # a wave that does not vary across the cell is a constant: every cell holds it exactly
        assert born_wave_factor(np.zeros(3), K_OUT, 3.0, p) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.slow
def test_wave_factor_is_the_born_term_of_a_single_constant_cell():
    # one cell, weak contrast: far field over (1 + E_0) equals that of a quadratic field over (1 + E_2)
    omega, h = 300.0, 5.0
    k_in = omega / REF.alpha * KHAT
    dirs = np.array([[0.6, 0.8, 0.0], [-0.8, 0.0, 0.6]])
    eps = 1e-3
    out = {}
    for p in (0, 2):
        f = []
        for sign in (1.0, -1.0):
            con = MaterialContrast(sign * eps * 2e9, sign * eps * 1e9, sign * eps * 100.0)
            res = solve_graded_octree(
                omega, REF, con, np.zeros((1, 3)), np.array([h]), lambda _x: 1.0, KHAT, KHAT, "P", p=p, r=0
            )
            f.append(octree_far_field(res, dirs, 1e9))
        out[p] = [(f[0][w] - f[1][w]) / (2 * eps) for w in (0, 1)]
    for w, speed in ((0, REF.alpha), (1, REF.beta)):
        fac = {p: np.array([born_wave_factor(k_in, omega / speed * d, h, p) for d in dirs]) for p in (0, 2)}
        a, b = out[0][w] / fac[0][:, None], out[2][w] / fac[2][:, None]
        assert np.abs(a - b).max() < 1e-5 * np.abs(b).max()
        # and the factor matters: without it the two differ by far more
        assert np.abs(out[0][w] - out[2][w]).max() > 1e-3 * np.abs(b).max()


@pytest.mark.slow
def test_born_octree_is_the_weak_contrast_limit_of_the_solver():
    # a tree of two leaf sizes on the graded sphere, linear cells: no solve against a central difference
    c2, h2 = uniform_leaves(RADIUS, 2)
    cm, hm = refine_leaves(c2, h2, np.arange(len(c2)) % 4 == 1)
    dirs = np.array([[0.6, 0.8, 0.0], [-0.8, 0.0, 0.6], [0.0, 0.0, 1.0]])
    eps = 1e-3
    f = []
    for sign in (1.0, -1.0):
        con = MaterialContrast(sign * eps * 2e9, sign * eps * 1e9, sign * eps * 100.0)
        res = solve_graded_octree(OMEGA, REF, con, cm, hm, _profile, KHAT, KHAT, "P", p=1, r=1)
        f.append(sum(octree_far_field(res, dirs, 1e9)))
    by_difference = (f[0] - f[1]) / (2 * eps)
    direct = sum(
        octree_far_field(
            born_octree(OMEGA, REF, CON, cm, hm, _profile, KHAT, KHAT, "P", p=1, r=1), dirs, 1e9
        )
    )
    assert np.abs(direct - by_difference).max() < 1e-5 * np.abs(direct).max()


@pytest.mark.slow
def test_born_series_first_term_is_born_octree_and_its_sum_is_the_solve():
    # a tree of two leaf sizes, linear cells: term 1 is the projected incident wave, and the partial sums
    # of the series converge to the dense solve (the contrast is weak enough for the series to converge)
    c2, h2 = uniform_leaves(RADIUS, 2)
    cm, hm = refine_leaves(c2, h2, np.arange(len(c2)) % 4 == 1)
    dirs = np.array([[0.6, 0.8, 0.0], [-0.8, 0.0, 0.6], [0.0, 0.0, 1.0]])
    con = MaterialContrast(0.3 * CON.Dlambda, 0.3 * CON.Dmu, 0.3 * CON.Drho)
    terms = born_series_octree(OMEGA, REF, con, cm, hm, _profile, KHAT, KHAT, "P", 12, p=1, r=1)
    born = born_octree(OMEGA, REF, con, cm, hm, _profile, KHAT, KHAT, "P", p=1, r=1)
    t1 = sum(octree_far_field(terms[0], dirs, 1e9))
    assert np.abs(t1 - sum(octree_far_field(born, dirs, 1e9))).max() < 1e-12 * np.abs(t1).max()
    full = sum(
        octree_far_field(
            solve_graded_octree(OMEGA, REF, con, cm, hm, _profile, KHAT, KHAT, "P", p=1, r=1), dirs, 1e9
        )
    )
    partial = sum(sum(octree_far_field(t, dirs, 1e9)) for t in terms)
    sizes = [np.abs(sum(octree_far_field(t, dirs, 1e9))).max() for t in terms]
    assert sizes[-1] < 1e-9 * sizes[0]  # the series has converged
    assert np.abs(partial - full).max() < 1e-9 * np.abs(full).max()


def test_born_series_needs_one_term():
    c2, h2 = uniform_leaves(RADIUS, 2)
    with pytest.raises(ValueError, match="orders >= 1"):
        born_series_octree(OMEGA, REF, CON, c2, h2, _profile, KHAT, KHAT, "P", 0)


@pytest.mark.slow
@pytest.mark.parametrize("n_source, n_test", [(10, 4), (20, 4)])
def test_tree_blocks_by_symmetry_equal_the_blocks_computed_directly(n_source, n_test):
    # cells two sizes apart at relative positions that are images of one another under the cube group:
    # each is computed afresh by octree_block and drawn from the symmetry cache
    unit = 0.5 * H
    tree = TreeBlocks(OMEGA, REF, unit, n_source, n_test)
    for h_field, h_source in ((2 * H, 0.5 * H), (0.5 * H, 2 * H)):
        for rel in ((11, 5, -3), (-5, 3, 11), (3, -11, -5), (7, 5, 1)):
            direct = octree_block(
                (0.0, 0.0, 0.0),
                h_field,
                tuple(-unit * r for r in rel),
                h_source,
                OMEGA,
                REF,
                n_source,
                n_test,
            )
            cached = tree(rel, h_field, h_source)
            assert np.abs(cached - direct).max() < 1e-12 * np.abs(direct).max()
    # three of the four positions are one orbit: two canonical blocks per pair of sizes
    assert tree.computed == 4


@pytest.mark.slow
def test_block_cache_carries_blocks_between_solves_and_refuses_another_frequency():
    c2, h2 = uniform_leaves(RADIUS, 2)
    cm, hm = refine_leaves(c2, h2, np.arange(len(c2)) % 4 == 1)
    cache: dict = {}
    first = solve_graded_octree(
        OMEGA, REF, CON, cm, hm, _profile, KHAT, KHAT, "P", p=0, r=0, block_cache=cache
    )
    done = sum(v.computed for k, v in cache.items() if k[0] == "tree")
    again = solve_graded_octree(
        OMEGA, REF, CON, cm, hm, _profile, KHAT, KHAT, "P", p=0, r=0, block_cache=cache
    )
    fresh = solve_graded_octree(OMEGA, REF, CON, cm, hm, _profile, KHAT, KHAT, "P", p=0, r=0)
    assert sum(v.computed for k, v in cache.items() if k[0] == "tree") == done  # nothing recomputed
    assert np.array_equal(first.psi, again.psi)
    assert np.abs(first.psi - fresh.psi).max() < 1e-12 * np.abs(fresh.psi).max()
    with pytest.raises(ValueError) as err:
        solve_graded_octree(
            2 * OMEGA, REF, CON, cm, hm, _profile, KHAT, KHAT, "P", p=0, r=0, block_cache=cache
        )
    msg = str(err.value)
    assert "block_cache" in msg and "Fix:" in msg and str(float(OMEGA)) in msg


def test_wave_factor_agrees_with_the_symbolic_calculation():
    # 30-digit values from Mathematica/AdaptiveOctree_WaveFactor.wl, which also builds the factor directly
    # (project, multiply, integrate) and derives its leading term
    import json
    import re
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "Mathematica" / "AdaptiveOctree_wave_factor.json"
    cases = json.loads(path.read_text())
    assert len(cases) == 36
    for c in cases:
        m = re.match(r"\s*(-?[0-9.]+)(?:`[0-9.]*)?(?:\*\^(-?[0-9]+))?", c["factor"])
        expected = float(m.group(1)) * 10.0 ** int(m.group(2) or 0)
        got = born_wave_factor(np.array(c["k_in"]), np.array(c["k_out"]), c["h"], c["p"])
        assert got == pytest.approx(expected, rel=1e-13)
