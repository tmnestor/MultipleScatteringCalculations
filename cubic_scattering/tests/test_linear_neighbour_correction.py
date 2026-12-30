"""The neighbour correction of linear cells: sixth order (graded_voxel/neighbour_correction.py, LinearNeighbourCorrection)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering.graded_voxel.neighbour_correction import (
    _ENTRIES,
    _PATTERNS,
    LinearNeighbourCorrection,
    static_strain_along_axis,
    static_strain_of_pattern,
)

from .test_neighbour_correction import _number, _paper_rows

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import measure_corrected_linear_cells as linear  # noqa: E402
import measure_error_from_fields as fields  # noqa: E402
from measure_corrected_solver_times import overtaken  # noqa: E402

REF = linear.REF
RECORD = json.loads((SCRIPTS / "measure_corrected_linear_cells.json").read_text())


def test_the_static_operator_of_a_pattern() -> None:
    """Along an axis the operator of constant cells; in a plane the closed form against the sum over the harmonics."""
    for j, diagonal in enumerate(static_strain_along_axis(REF)):
        assert np.allclose(static_strain_of_pattern(REF, j, j), np.diag(diagonal), rtol=1e-13, atol=1e-25)

    def summed(i: int, j: int, terms: int) -> np.ndarray:
        m = np.arange(1, terms + 1, dtype=float)
        a, b = np.meshgrid(m, m, indexing="ij")
        w = 1 / (a * b) ** 2
        mixed = float((w * (a * b) ** 2 / (a**2 + b**2) ** 2).sum() / w.sum())
        # any operator quadratic and quartic in the cosines is fixed by its value at 45 degrees and on the axes
        at = np.zeros(3)
        at[i] = at[j] = 1.0
        there, mirrored = fields.gamma(at), fields.gamma(at * np.where(np.arange(3) == j, -1.0, 1.0))
        ends = 0.5 * (fields.gamma(np.eye(3)[i]) + fields.gamma(np.eye(3)[j]))
        return ends + 4 * mixed * (0.5 * (there + mirrored) - ends)

    for i, j in ((0, 1), (0, 2), (1, 2)):
        coarse, fine = summed(i, j, 400), summed(i, j, 800)
        g = 2 * fine - coarse  # the tail falls as 1 / terms
        want = np.array([[g[a, b, c, d] * (1 if a == b else 2) for c, d in _ENTRIES] for a, b in _ENTRIES])
        got = static_strain_of_pattern(REF, i, j)[3:, 3:]
        assert np.abs(got - want).max() < 1e-5 * np.abs(want).max()


def test_the_source_is_the_leading_error_of_polynomial_fields() -> None:
    """In the inner cells of a box, for linear fields and contrasts whose second derivatives are set by hand.

    chi, psi and D are quadratic, so that their slopes change by the same amount from cell to cell and the differences are exact. The sum of
    chi^T M psi over a cell must be that of the formula, evaluated here from the derivatives.
    """
    rng = np.random.default_rng(5)
    grid = np.stack(np.meshgrid(*[np.arange(7)] * 3, indexing="ij"), -1).reshape(-1, 3)
    middle = np.flatnonzero((grid == 3).all(axis=1))[0]
    x = 2.0 * (grid - 3)  # centres, in units of h

    def quadratic(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Value, slopes and curvature at the middle cell, and the (N, 4, ...) coefficients of its cells."""
        value, slope, bend = (
            rng.normal(size=shape),
            rng.normal(size=(3, *shape)),
            rng.normal(size=(3, 3, *shape)),
        )
        bend = 0.5 * (bend + np.swapaxes(bend, 0, 1))
        slopes = slope[None] + np.einsum("na,ab...->nb...", x, bend)
        means = (
            value + np.einsum("na,a...->n...", x, slope) + 0.5 * np.einsum("na,nb,ab...->n...", x, x, bend)
        )
        return slope, bend, np.concatenate([means[:, None], slopes], axis=1)

    d_slope, d_bend, delta = quadratic((9, 9))
    p_slope, p_bend, psi = quadratic((9,))
    correction = LinearNeighbourCorrection(grid, delta, REF)
    # chi confined to the middle cell's coefficient of 1 and of each slope: the terms that need no neighbour of chi
    source = correction.source(psi)
    d0, p0 = delta[middle, 0], psi[middle, 0]
    want = np.zeros(9)
    for i, j, w in _PATTERNS:
        g = static_strain_of_pattern(REF, i, j)
        lost = d_bend[i, j] @ p0 + d0 @ p_bend[i, j]
        want += w * d_bend[i, j] @ (p_bend[i, j] + g @ lost)
    assert np.allclose(source[middle, 0], want, rtol=1e-11)


def test_the_solver_gives_the_record() -> None:
    exact = linear.exact_amplitudes(2.0, 1.0)
    got = linear.run("corrected_linear", 11, 2.0, 1.0, exact)
    want = next(row for row in RECORD["cost"][0]["rows"]["corrected_linear"] if row["n"] == 11)
    assert got["error"] == pytest.approx(want["error"], rel=1e-3)


def test_the_record_is_of_sixth_order() -> None:
    assert [(c["ka_s"], c["scale"]) for c in RECORD["sphere"]] == list(linear.CASES)
    for case in RECORD["sphere"]:
        plain, corrected = case["linear"], case["corrected_linear"]
        assert 3.7 < plain[-1]["order"] < 4.1
        assert 5.4 < corrected[-1]["order"] < 6.2 and corrected[-1]["order"] > corrected[-2]["order"]
        assert corrected[1]["error"] < plain[1]["error"] / 3
        assert corrected[1]["products"] <= plain[1]["products"] + 1


def test_the_record_of_costs() -> None:
    """Corrected linear cells are faster than quadratic ones at every error that both reached."""
    for case in RECORD["cost"]:
        compared = 0
        for got in case["at_equal_error"].values():
            if got["corrected_linear"] and got["quadratic"]:
                assert got["corrected_linear"]["seconds"] < got["quadratic"]["seconds"]
                compared += 1
        assert compared >= 3


def test_the_tables_in_the_paper_are_the_record() -> None:
    shorts = ("weak", "eight", "strong", "softer", "short")
    rows = _paper_rows("tab:neighbourlinear")
    assert len(rows) == len(shorts)
    for row, case, short in zip(rows, RECORD["sphere"], shorts, strict=True):
        plain, corrected = case["linear"][-1], case["corrected_linear"]
        assert [r["n"] for r in (plain, *corrected[1:])] == [25, 25, 32]
        assert [r["unknowns"] for r in corrected[1:]] == [351540, 711360]
        assert (float(row[0]), float(row[1])) == (case["ka_s"], case["scale"])
        want = [float(f"{r['error']:.1e}") for r in (plain, *corrected[1:])]
        assert [_number(row[i]) for i in (2, 4, 6)] == want
        arms = ("plain:18-25", "corrected:18-25", "corrected:25-32")
        assert [row[i] for i in (3, 5, 7)] == [f"\\ord{{neighbour-linear-{short}-{arm}}}" for arm in arms]
    rows, scale = _paper_rows("tab:neighbourlinearcost"), 0.0
    assert len(rows) == 8
    record = {case["scale"]: case["at_equal_error"] for case in RECORD["cost"]}
    for first, error, *entries in rows:
        scale = float(first) if first else scale
        got = record[scale][f"{_number(error):g}"]
        ways = [got[way] for way in ("corrected_constant", "corrected_linear", "quadratic")]
        want = [w and w[key] for key in ("seconds", "solve_s") for w in ways]
        for entry, value in zip(entries, want, strict=True):
            assert (entry == "--") == (value is None)
            if value is not None:
                assert float(entry) == float(f"{value:.2f}" if value < 1 else f"{value:.1f}")


def test_what_the_paper_says_of_the_costs() -> None:
    """The factors and crossings quoted in the text beside the tables."""
    gains = [c["linear"][-1]["error"] / c["corrected_linear"][1]["error"] for c in RECORD["sphere"]]
    assert [round(f(gains), 1) for f in (min, max)] == [3.5, 7.7]
    both = [
        (got["quadratic"], got["corrected_linear"])
        for case in RECORD["cost"]
        for got in case["at_equal_error"].values()
        if got["quadratic"] and got["corrected_linear"]
    ]
    whole = [q["seconds"] / c["seconds"] for q, c in both]
    assert 1.35 < min(whole) and max(whole) < 1.6
    assert all(0.8 < q["solve_s"] / c["solve_s"] < 1.1 for q, c in both)
    assert all(0.67 < q["unknowns"] / c["unknowns"] < 0.72 for q, c in both)
    weak, strong = (case["rows"] for case in RECORD["cost"])
    ways = ("corrected_constant", "corrected_linear")
    for cost, error in (("seconds", 5e-6), ("solve_s", 1.3e-6)):
        assert overtaken(*(weak[w] for w in ways), cost)["measured"] == pytest.approx(error, rel=0.06)
    assert overtaken(weak["corrected_constant"], weak["quadratic"], "seconds")["measured"] == pytest.approx(
        9e-7, rel=0.05
    )
    found = overtaken(*(strong[w] for w in ways), "seconds")
    assert "measured" not in found and found["smallest_common_error"] == pytest.approx(1.1e-6, rel=0.05)
