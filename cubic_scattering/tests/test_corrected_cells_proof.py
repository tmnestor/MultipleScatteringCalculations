"""The steps of the proof of order for cells with neighbour correction (scripts/check_corrected_cells.py; the Error paper, app:proof)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check_corrected_cells as proof  # noqa: E402

RECORD = json.loads((SCRIPTS / "check_corrected_cells.json").read_text())


def test_the_error_in_four_terms() -> None:
    """eq:errorsplitM, an identity of linear algebra, with random operators."""
    rng = np.random.default_rng(4)
    k, d, f = (0.1 * rng.normal(size=(12, 12)) for _ in range(3))
    psi0, chi0 = rng.normal(size=(2, 12))
    one = np.eye(12)
    psi, chi = np.linalg.solve(one - k @ d, psi0), np.linalg.solve(one - k.T @ d.T, chi0)
    error = chi0 @ f @ np.linalg.solve(one - k @ f, psi0) - chi0 @ d @ psi
    lost, lost_o = (f - d) @ psi, (f - d).T @ chi
    seen = f @ k @ lost
    terms = chi @ lost + lost_o @ k @ lost + (k.T @ lost_o) @ seen
    terms += (f.T @ k.T @ lost_o) @ np.linalg.solve(one - k @ f, k @ seen)
    assert terms == pytest.approx(error, rel=1e-11)


def test_the_operators_of_the_condition_are_projectors() -> None:
    for g in proof.PROJECTORS:
        assert np.allclose(g @ g, g, atol=1e-13) and np.trace(g) == pytest.approx(3.0)


@pytest.mark.parametrize("degree", [0, 1])
def test_the_condition_is_a_lower_bound(degree: int) -> None:
    """The form 1 + s + M on a cube of cells lies above it, for soft and for stiff materials; M is symmetric for one material."""
    for shares in ((-0.4, -0.4), (-0.8, -0.1), (-0.1, -0.7), (2.0, 1.0)):
        s = proof.relative_contrast(shares[0] * proof.LAM, shares[1] * proof.MU)
        form = proof.corrected_form(degree, 3 - degree, s)
        assert np.abs(form - form.T).max() < 1e-12
        assert np.linalg.eigvalsh(np.eye(len(form)) + form)[0] > proof.condition(s, degree) - 1e-10


def test_a_body_nowhere_softer_needs_no_condition() -> None:
    for lam, mu in ((0.0, 0.0), (3.0, 0.5), (0.0, 9.0)):
        s = proof.relative_contrast(lam * proof.LAM, mu * proof.MU)
        assert min(proof.condition(s, 0), proof.condition(s, 1)) > 1.0 - 1e-12


def test_the_field_that_the_cells_see_is_one_order_smaller() -> None:
    for degree in (0, 1):
        rows = [r for r in RECORD["lemma"] if r["degree"] == degree]
        seen = [r["orders"]["seen"] for r in rows[1:]]
        assert rows[-1]["orders"]["field"] == pytest.approx(degree + 1, abs=0.06)
        assert seen == sorted(seen) and degree + 1.75 < seen[-1] < degree + 2.0


def test_what_the_paper_says_of_the_condition() -> None:
    bodies = {(r["body"], r["multiple"]): r for r in RECORD["bodies"]}
    for multiple in (1.0, 8.0, 32.0):
        assert min(bodies["graded sphere", multiple][k] for k in ("constant", "linear")) > 1.0 - 1e-12
    softer, irregular = bodies["graded sphere", -7.0], bodies["irregular", 4.0]
    assert (round(softer["constant"], 2), round(softer["linear"], 2)) == (0.02, 0.37)
    assert round(irregular["constant"], 2) == -0.32 and irregular["linear"] > 0.1
    cubes = {(r["degree"], r["n"], r["taken"]): r for r in RECORD["soft_cubes"]}
    half, tenth, linear = cubes[0, 6, 0.5], cubes[0, 6, 0.9], cubes[1, 4, 0.9]
    assert (round(half["inverse"], 1), round(half["inverse_without"], 1)) == (2.6, 2.0)
    assert (float(f"{tenth['inverse']:.1g}"), round(tenth["inverse_without"])) == (5000.0, 8)
    assert (round(linear["inverse"], 1), round(linear["inverse_without"], 1)) == (9.9, 9.8)
    assert all(r["least"] > r["condition"] for r in RECORD["soft_cubes"])


def test_the_order_does_not_depend_on_where_the_grid_lies_once_averaged() -> None:
    one, linear_one, three = (r["rows"] for r in RECORD["position"])
    assert all(3.9 < r["order"] < 4.1 for r in one[1:]) and all(5.85 < r["order"] < 6.15 for r in three[1:])
    assert all(r["scatter"] > 0.3 * r["mean"] for r in linear_one)


def test_no_solve_is_needed_at_first_order() -> None:
    """The amplitudes built from the incident wave alone against the solver's, for the body with 1e-7 of its contrast."""
    m = proof.irregular
    omega = 3.0 * m.PAPER_REF.beta / m.A
    lobes = m.weakened(m.FIRST, m.WEAK)
    for degree in (0, 1):
        got = m.amplitudes(proof.first_order(lobes, omega, 8, degree), m.DIRECTIONS)
        want = m.amplitudes(m.solve(lobes, omega, 8, degree, True), m.DIRECTIONS)
        assert m.relative(got, want) < 1e-6
