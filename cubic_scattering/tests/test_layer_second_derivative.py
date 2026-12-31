"""The second derivative of the layer's field: its kernels, and the local term that the modulus brings."""

import json
import sys
from pathlib import Path

import mpmath as mp
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import check_layer_second_derivative as cld  # noqa: E402


@pytest.fixture(scope="module")
def row() -> dict:
    return cld.measure(300)


def test_the_kernels_of_two_depths(row):
    assert len(row["pairs"]) == 4
    assert max(max(v) for v in row["pairs"].values()) < 1e-18


def test_the_local_term_belongs_to_the_modulus(row):
    assert max(row["whole"]["modulus"]) < 1e-18
    assert max(row["whole"]["compliance, kernels alone"]) < 1e-18
    assert max(row["size, compliance over modulus"]) < 0.2


def test_density_and_modulus_exchanged_change_the_sign_of_the_reflection_only():
    with mp.workdps(cld.DIGITS):
        layer = cld.Layer()
        (one, _), (other, kernel) = layer.pair("rho", "M"), layer.pair("M", "rho")
        assert abs(one[0] + other[0]) < 1e-18 * abs(one[0])
        assert abs(one[1] - other[1]) < 1e-18 * abs(one[1])
        # and a kernel with the two exchanged would be seen: it differs by twice the reflection
        assert cld.difference(one, kernel)[0] == pytest.approx(2.0)


def test_scattering_repeated_at_one_depth_is_linear_in_the_compliance():
    errors = {w: cld.measure(w)["first-order term at 1.5 M_P"] for w in (60, 600)}
    for n in range(2):
        assert errors[60]["compliance"][n] < 5e-3
        assert errors[600]["compliance"][n] == pytest.approx(10 * errors[60]["compliance"][n], rel=0.05)
        assert errors[60]["modulus"][n] == pytest.approx(0.5, abs=0.01)


def test_the_stored_record_is_what_the_paper_quotes():
    record = json.loads(cld.OUT.read_text())
    assert [r["omega"] for r in record["rows"]] == [60, 300, 600]
    errors = [
        v
        for r in record["rows"]
        for group in ("pairs", "whole")
        for pair in r[group].values()
        for v in pair
    ]
    assert max(errors) < 1e-21
