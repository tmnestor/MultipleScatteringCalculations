"""The sizes and prices of a comparison with an independent code (scripts/estimate_layered_comparison.py)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import estimate_layered_comparison as study  # noqa: E402

RECORD = json.loads((ROOT / "scripts" / "estimate_layered_comparison.json").read_text())


def test_the_record_is_that_of_the_script() -> None:
    for name, margin in (
        ("strict", study.WINDOW * study.BELOW[0] / 2.0),
        ("absorbing", study.ABSORBING_MARGIN),
    ):
        for key, value in study.mesh(margin).items():
            assert RECORD["specfem"][name][key] == pytest.approx(value)


def test_nothing_returns_from_the_strict_boundary_inside_the_window() -> None:
    assert 2.0 * RECORD["specfem"]["strict"]["margin_km"] / study.BELOW[0] >= study.WINDOW - 1e-12


def test_the_time_step_is_stable_for_the_smallest_gap_between_points() -> None:
    mesh = study.mesh(3.0)
    duration = (2.0 * study.HALF_WIDTH * study.ACROSS + 6.0) / study.ABOVE[0] + study.WINDOW
    assert duration / mesh["steps"] * study.BELOW[0] <= study.COURANT * 0.1727 * mesh["element_km"]


def test_what_the_review_says() -> None:
    strict, near = RECORD["specfem"]["strict"], RECORD["specfem"]["absorbing"]
    assert round(strict["elements"], -4) == 750_000 and round(strict["steps"], -2) == 2300
    assert (round(strict["single_GB"]), round(strict["double_GB"])) == (7, 15)
    assert 0.4 < strict["hours"]["r7g.2xlarge"] < 0.6 and strict["dollars"]["r7g.2xlarge"] < 0.3
    assert round(near["elements"], -3) == 20_000 and near["hours"]["r7g.2xlarge"] < 1 / 60
    assert near["dollars"]["r7g.2xlarge"] < 0.01
    assert [round(x, 1) for x in RECORD["S_wavelengths_across"]] == [1.3, 2.5, 3.8]
    assert RECORD["product"]["cells"] == 9216 and round(RECORD["product"]["product_s"]) == 56
    assert RECORD["products_per_solve"] == [16, 19] and [round(m) for m in RECORD["iteration_minutes"]] == [
        15,
        18,
    ]
    assert [round(m) for m in RECORD["set_up_minutes"]] == [6, 11]
