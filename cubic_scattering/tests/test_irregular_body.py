"""The irregular body in three versions of the medium: its geometry, its exact first-order field, its record."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import measure_irregular_body as body  # noqa: E402


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads((SCRIPTS / "measure_irregular_body.json").read_text())


def test_every_lobe_lies_within_the_radius_and_the_contrast_is_moderate() -> None:
    points = np.random.default_rng(3).uniform(-1.3, 1.3, (200_000, 3)) * body.A
    outside = np.linalg.norm(points, axis=1) > body.A
    for _, lobes in body.VERSIONS.values():
        shapes = np.array([body.shape(lobe, points) for lobe in lobes])
        assert np.all(shapes[:, outside] == 0.0)
        assert np.abs(np.array([lobe.contrast for lobe in lobes]).T @ shapes).max() < 0.25


def test_the_body_has_none_of_the_cube_s_symmetries() -> None:
    from cubic_scattering.graded_voxel.fft import signed_permutations

    points = np.random.default_rng(4).uniform(-0.7, 0.7, (4000, 3)) * body.A
    lobes = body.FIRST
    here = sum(body.shape(lobe, points) * lobe.contrast[1] for lobe in lobes)
    for q in signed_permutations():
        if np.array_equal(q, np.eye(3)):
            continue
        there = sum(body.shape(lobe, points @ q.T) * lobe.contrast[1] for lobe in lobes)
        assert np.abs(there - here).max() > 0.05


@pytest.mark.parametrize("lobe", body.FIRST)
def test_the_transform_of_a_lobe_is_its_volume_integral(lobe) -> None:
    g = np.linspace(-1.0, 1.0, 81) * body.A
    x = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    q = np.array([0.02, -0.03, 0.025])
    direct = (body.shape(lobe, x) * np.exp(-1j * x @ q)).sum() * (g[1] - g[0]) ** 3
    assert abs(body.lobe_transform(lobe, q) / direct - 1.0) < 1e-5


def test_weak_cells_give_the_exact_first_order_field() -> None:
    ref, lobes = body.VERSIONS["slower"]
    weak = body.weakened(lobes, body.WEAK)
    omega = 1.0 * ref.beta / body.A
    want = body.born(ref, weak, omega, body.DIRECTIONS)
    errors = [
        body.relative(body.amplitudes(body.solve(ref, weak, omega, n, 1), body.DIRECTIONS), want)
        for n in (6, 12)
    ]
    assert errors[1] < 3e-4
    assert errors[0] / errors[1] > 10.0  # fourth order is 16


def test_energy_and_reciprocity_improve_with_the_grid(record) -> None:
    rows = {(r["version"], r["k_S_a"], r["degree"], r["across"]): r for r in record["laws"]}
    assert len(rows) == len(body.VERSIONS) * len(body.CHECK_KA) * len(body.LAW_GRIDS)
    for name in body.VERSIONS:
        for ka in body.CHECK_KA:
            for coarse, fine in (((1, 8), (1, 16)), ((2, 8), (2, 12))):
                for law in ("energy", "P_to_P", "P_to_S"):
                    assert abs(rows[name, ka, *fine][law]) < 0.3 * abs(rows[name, ka, *coarse][law])
    again = rows["first", 3.0, 1, 8]
    ref, lobes = body.VERSIONS["first"]
    assert body.energy(body.solve(ref, lobes, 3.0 * ref.beta / body.A, 8, 1)) == pytest.approx(
        again["energy"], rel=1e-4
    )


def test_the_record_covers_every_version_and_grid(record) -> None:
    rows = record["checks"]["grids"]
    assert len(rows) == len(body.VERSIONS) * len(body.CHECK_KA) * len(body.GRIDS)
    for name in body.VERSIONS:
        for ka in body.CHECK_KA:
            by_grid = {
                (r["degree"], r["across"]): r for r in rows if (r["version"], r["k_S_a"]) == (name, ka)
            }
            for key in ("against_the_finest", "weak_against_the_exact_first_order"):
                assert by_grid[1, 6][key] > by_grid[1, 8][key] > by_grid[1, 12][key] > by_grid[1, 16][key]
                assert by_grid[2, 6][key] > by_grid[2, 8][key] > by_grid[2, 10][key]
                assert by_grid[2, 8][key] < 0.5 * by_grid[1, 8][key]


def test_the_record_of_the_cost(record) -> None:
    """Both routes give the same blocks, and the totals are those of the stored steps."""
    cost = record["cost"]
    runs = cost["frequencies"] * cost["versions"]
    for grid in cost["grids"]:
        assert grid["largest_difference_of_the_routes"] < 2e-14
        mean = grid["per_frequency_mean_s"]
        shared = mean["rest_of_operator"] + mean["solve"] + mean["receivers"]
        assert grid["all_versions_table_s"] == pytest.approx(
            grid["first_use_s"] + runs * (shared + mean["table"])
        )
        assert grid["all_versions_quadrature_s"] == pytest.approx(
            2 * grid["static_once_s"] + runs * (shared + mean["quadrature"])
        )
        assert mean["table"] < mean["quadrature"]


def test_the_record_of_the_sections(record) -> None:
    rows = record["sections"]["versions"]
    assert {r["version"] for r in rows} == set(body.VERSIONS)
    for r in rows:  # the change of the medium stands far above the error of the cells
        assert 100.0 * r["difference_over_peak"] < record["sections"]["changed_minus_first_over_peak"]
        assert r["late_over_peak"] < 1e-3


def test_the_sweep_against_the_fastest_quadrature() -> None:
    """The routes agree, and the saving stored before is an overstatement on every grid."""
    record = json.loads((SCRIPTS / "measure_sweep_against_fastest_quadrature.json").read_text())
    assert [r["n_sub"] for r in record["grids"]] == [6, 10, 14]
    for r in record["grids"]:
        assert r["largest_difference_of_the_routes"] < 1e-14
        for sweep in r["sweeps"].values():
            assert sweep["quadrature_over_series"] < sweep["as_stored_before"]
    for case in record["touching"]:
        assert case["table_per_frequency_s"] < case["dynamic_per_frequency_s"] < case["static_once_s"]


def test_the_paper_prints_the_stored_errors(record) -> None:
    """Each row of the paper's table of errors is the largest of the three versions in the record."""
    paper = SCRIPTS.parent / "LatexPDFs" / "ExactCouplingIntegrals" / "PolynomialCubeIntegrals.tex"
    text = paper.read_text()
    table = text[: text.index(r"\label{tab:irregular}")].rsplit(r"\midrule", 1)[1]
    rows = [line for line in table.splitlines() if r"\times" in line]
    assert len(rows) == len(body.GRIDS)
    for line, (p, n) in zip(rows, body.GRIDS, strict=True):
        printed = [float(f"{m}e{e}") for m, e in re.findall(r"\$([\d.]+)\\times10\^\{(-\d+)\}\$", line)]
        stored = [
            max(
                r[key]
                for r in record["checks"]["grids"]
                if (r["degree"], r["across"], r["k_S_a"]) == (p, n, ka)
            )
            for key in ("weak_against_the_exact_first_order", "against_the_finest")
            for ka in body.CHECK_KA
        ]
        assert f"${n}$" in line
        assert printed == [float(f"{x:.1e}") for x in stored]
