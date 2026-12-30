"""The neighbour correction on a body that is not a sphere (scripts/measure_neighbour_correction_irregular.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import measure_neighbour_correction_irregular as irregular  # noqa: E402

RECORD = json.loads((SCRIPTS / "measure_neighbour_correction_irregular.json").read_text())


def _by_grid(rows: list[dict]) -> dict[int, dict]:
    return {row["n"]: row for row in rows}


def test_the_contrast_is_not_one_profile_times_an_operator() -> None:
    """What makes the body more than a second sphere: the ratio of the contrasts changes from place to place."""
    points = np.array(irregular.A * np.array([lobe.centre for lobe in irregular.FIRST]))
    shares = np.array([irregular.batch(lobe).batch(points) for lobe in irregular.FIRST])  # (lobes, points)
    total = shares.T @ np.array([lobe.contrast for lobe in irregular.FIRST])
    assert np.ptp(total[:, 2] / total[:, 1]) > 0.1


def test_a_small_run_gives_the_record() -> None:
    omega = 3.0 * irregular.PAPER_REF.beta / irregular.A
    lobes = irregular.weakened(irregular.FIRST, irregular.WEAK)
    want = irregular.born(irregular.PAPER_REF, lobes, omega, irregular.DIRECTIONS)
    for way in ("constant", "corrected"):
        got = irregular.amplitudes(
            irregular.solve(lobes, omega, 12, 0, way == "corrected"), irregular.DIRECTIONS
        )
        stored = _by_grid(RECORD["weak"][1][way])[12]["error"]
        assert irregular.relative(got, want) == pytest.approx(stored, rel=1e-3)


def test_the_record_is_of_fourth_order() -> None:
    assert [(c["k_S_a"], c["multiple"]) for c in RECORD["full"]] == [tuple(c) for c in irregular.CASES]
    for case in RECORD["full"]:
        constant, corrected = _by_grid(case["constant"]), _by_grid(case["corrected"])
        assert corrected[24]["error"] > 10 * case["reference_error"]  # the grids whose order is quoted
        assert 3.7 < corrected[24]["order"] < 4.2 and 1.7 < constant[24]["order"] < 2.1
        assert constant[32]["error"] > 50 * corrected[32]["error"]
    for case in RECORD["weak"]:
        a, b = (_by_grid(case["corrected"])[n]["error"] for n in (12, 53))
        assert 3.7 < np.log(a / b) / np.log(53 / 12) < 4.1


def test_the_gain_on_linear_cells_that_the_paper_quotes() -> None:
    """At the unknowns of linear cells on 16 across: constant cells on 16 x 4^(1/3), interpolated."""
    ratios = []
    for case in RECORD["full"]:
        rows = case["corrected"]
        at = np.log(16 * 4 ** (1 / 3))
        error = np.exp(np.interp(at, np.log([r["n"] for r in rows]), np.log([r["error"] for r in rows])))
        ratios.append(_by_grid(case["linear"])[16]["error"] / error)
    assert [round(float(f(ratios)), 1) for f in (min, max)] == [2.7, 4.8]
