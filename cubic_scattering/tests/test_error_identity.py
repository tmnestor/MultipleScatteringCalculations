"""The error of the polynomial Galerkin cell as an exact identity (scripts/check_error_identity.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check_error_identity as check  # noqa: E402
import check_static_projector as static  # noqa: E402

PAPER = SCRIPTS.parent / "LatexPDFs" / "PolynomialVoxelError" / "PolynomialVoxelError.tex"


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


def test_the_static_operator_on_the_cells_is_a_compressed_projector() -> None:
    """On the solver's own blocks: self-adjoint in the energy product, spectrum in [0, 1], for linear fields."""
    q = static.projector(2, 1)
    assert np.abs(q - q.T).max() < 1e-14
    spectrum = np.linalg.eigvalsh(0.5 * (q + q.T))
    assert spectrum[0] > 0.0
    assert spectrum[-1] < 1.0


def test_the_inverse_is_within_its_bound() -> None:
    rows = json.loads((SCRIPTS / "check_static_projector.json").read_text())["rows"]
    assert len(rows) == 6
    for row in rows:
        assert 0.0 < row["spectrum"][0] < row["spectrum"][1] < 1.0
        assert all(r["largest_norm"] < r["bound"] for r in row["inverse"])
    text = " ".join(PAPER.read_text().split())
    low, high = min(r["spectrum"][0] for r in rows), max(r["spectrum"][1] for r in rows)
    assert f"its spectrum lies between ${low:.3f}$ and ${high:.3f}$" in text
    largest = max(r["largest_norm"] for row in rows for r in row["inverse"] if r["ratios"] == [0.02, 50.0])
    assert f"the inverse is at most ${largest:.0f}$ in the energy norm" in text


def test_the_paper_table_of_the_leading_error_is_the_record() -> None:
    record = json.loads((SCRIPTS / "check_error_identity.json").read_text())["contrasts"]
    table = (
        PAPER.read_text()
        .split(r"\label{tab:anycontrast}")[1]
        .split(r"\midrule")[1]
        .split(r"\bottomrule")[0]
    )
    rows = [[c.strip(" $\\") for c in line.split("&")] for line in table.splitlines() if "&" in line]
    assert len(rows) == 3
    for (_, density, modulus, *cells), c in zip(rows, record.values(), strict=True):
        assert (float(density), float(modulus)) == (c["density"], c["modulus"])
        off = [abs(complex(*r["error_over_leading"][-1]) - 1.0) for r in c["rows"] if r["p"] == r["r"]]
        printed = [float(x.replace(r"\times10^{", "e").rstrip("}")) for x in cells]
        assert printed == [float(f"{x:.1e}") for x in off]
