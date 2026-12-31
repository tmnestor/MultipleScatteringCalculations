"""Stored orders of convergence of a graded body: across an interface, and its control in a uniform medium."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import measure_graded_body_control as control  # noqa: E402
import measure_interface_graded_body as graded  # noqa: E402


def test_order_from_differences_returns_the_order_put_in():
    u, e = np.array([1.0 + 2.0j, -0.5]), np.array([0.3, 0.1j])
    fields = [u + e * n**-3.7 for n in (6.0, 8.0, 12.0)]
    assert control.order_from_differences(fields, (6, 8, 12)) == pytest.approx(3.7, abs=1e-3)


def test_orders_follow_from_the_stored_fields():
    fields, rows = graded.stored(), json.loads(graded.OUT.read_text())["rows"]
    assert [(row["p"], row["r"]) for row in rows] == [(0, 0), (1, 0), (1, 1)]
    for row in rows:
        for ns, order in zip(row["triples"], row["order_from_differences"], strict=True):
            got = control.order_from_differences([fields[row["p"], row["r"], n][0] for n in ns], ns)
            assert got == pytest.approx(order, abs=1e-6)


def test_a_contrast_that_varies_in_the_cells_raises_the_order():
    constant, wasted, linear = json.loads(graded.OUT.read_text())["rows"]
    for row in (constant, wasted):  # one value of the contrast in a cell: second order, whatever the field
        assert 1.9 < row["order"][-1] < 2.3
    assert min(linear["order_from_differences"]) > 3.5
    assert linear["error"][2] < 0.05 * constant["error"][2]  # at 8 cells across


def test_the_interface_is_no_worse_than_the_uniform_medium():
    """The same body on the same grids: errors within a quarter of each other, and the same dip in the order."""
    linear = json.loads(graded.OUT.read_text())["rows"][2]
    uniform = json.loads(control.OUT.read_text())
    np.testing.assert_allclose(linear["error"][:3], uniform["error"][:3], rtol=0.25)
    np.testing.assert_allclose(
        linear["order_from_differences"], uniform["order_from_differences"][:2], atol=0.15
    )
    assert uniform["order_from_differences"][3] > uniform["order_from_differences"][1]
