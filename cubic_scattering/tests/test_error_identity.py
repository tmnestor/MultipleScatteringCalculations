"""The error of the polynomial Galerkin cell as an exact identity (scripts/check_error_identity.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check_error_identity as check  # noqa: E402


@pytest.fixture(scope="module")
def layer() -> check.Layer:
    return check.Layer(4, 0.5, 2.0)


def test_the_response_is_that_of_the_wave_equation(layer: check.Layer) -> None:
    want = check.exact_by_integration(0.5, 2.0)
    assert abs(1j / (2.0 * check.M0 * check.K0) * layer.response - want) < 1e-12 * abs(want)


@pytest.mark.parametrize(("p", "r"), [(0, 0), (1, 1), (1, 0), (0, 2), (2, 1)])
def test_the_error_is_the_identity_and_its_three_parts(layer: check.Layer, p: int, r: int) -> None:
    run = layer.scheme(p, r)
    assert abs(run["error"]) > 1e-6 * abs(layer.response)
    assert abs(run["identity"] - run["error"]) < 1e-13 * abs(layer.response)
    assert abs(sum(run["parts"]) - run["error"]) < 1e-13 * abs(layer.response)


def test_the_record() -> None:
    """Nine pairs of degrees at three contrasts: the orders, and the leading term in closed form."""
    record = json.loads((SCRIPTS / "check_error_identity.json").read_text())["contrasts"]
    assert len(record) == 3
    for contrast in record.values():
        assert contrast["against_integration"] < 1e-13
        assert len(contrast["rows"]) == 9
        for row in contrast["rows"]:
            assert max(row["identity_off_by"], row["split_off_by"]) < 5e-14
            order = 2 * min(row["p"], row["r"]) + 2
            assert row["orders"][-1] == pytest.approx(order, abs=0.2)
            if row["p"] == row["r"]:
                off = [abs(complex(*z) - 1.0) for z in row["error_over_leading"]]
                assert off[-1] < 0.02
                assert np.log2(off[-2] / off[-1]) > 1.5  # the next term is two orders higher
