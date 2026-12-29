"""The accuracy records behind the papers on the cell integrals: complete, and measured with sound parts.

The power-basis script carries its own exact arithmetic (weights, local bases, starting moments of the recurrences),
so each part is checked here against the package or against quadrature. The stored records are checked for every case
the papers' tables use and for the conclusions drawn from them, not for their last digits.
"""

import itertools
import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import measure_power_basis_conditioning as power  # noqa: E402

from cubic_scattering.graded_voxel import blocks  # noqa: E402


def stored(name: str) -> dict:
    return json.loads((SCRIPTS / f"{name}.json").read_text())


@pytest.mark.parametrize("n_der", [0, 1, 2])
def test_exact_weights_are_the_packages(n_der: int) -> None:
    x = np.linspace(-2.0, 2.0, 7)
    for e_t, e_s in itertools.product(range(3), range(5)):
        ours, theirs = power.axis_pieces(e_t, e_s, n_der), blocks._axis_parts(e_t, e_s, n_der, 1.0)
        for (kind, lo, hi, poly), (kind2, lo2, hi2, poly2) in zip(ours, theirs, strict=True):
            assert (kind, lo, hi) == (kind2, lo2, hi2)
            value = sum(float(c) * x**k for k, c in enumerate(poly))
            expected = poly2(x) if callable(poly2) else np.full_like(x, poly2)
            assert np.allclose(value, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("basis", ["power", "legendre"])
def test_local_bases_reproduce_the_polynomial(basis: str) -> None:
    poly = power.axis_pieces(2, 3, 0)[1][3]
    coefs = power.basis_coefficients(poly, 0, basis)
    for sigma in (0, 1, 2):  # tau = sigma here, and P_k(tau - 1) at the ends and the middle
        fns = [power.poly_at(power.local_poly(k, 0, basis), sigma) for k in range(len(coefs))]
        assert sum(c * f for c, f in zip(coefs, fns, strict=True)) == power.poly_at(poly, sigma)


@pytest.mark.parametrize(("r", "a2", "low", "n"), [(0, 1, 1, -3), (7, 5, 1, 1), (12, 1, 0, -1)])
def test_edge_moments_against_quadrature(r: int, a2: int, low: int, n: int) -> None:
    exact = mp.quad(lambda u: u**r * (a2 + (u + low) ** 2) ** (mp.mpf(n) / 2), [0, 1])
    assert abs(power.edge_moment(r, a2, low, n) - exact) < mp.mpf(10) ** -22 * exact


def test_face_moment_against_a_gauss_rule() -> None:
    x, w = np.polynomial.legendre.leggauss(40)
    u, w = (x + 1) / 2, w / 2
    s = np.sqrt(1 + (u[:, None] + 1) ** 2 + u[None, :] ** 2)
    rule = float((w * u**3) @ (1 / s) @ (w * u**2))
    assert float(power.face_moment(3, 2, 1, 1, 0, -1)) == pytest.approx(rule, rel=1e-13)


def test_a_term_in_the_power_basis_is_the_term_less_accurately() -> None:
    m, idx, off = 1, (0, 0), (1, 1, 0)
    stable = blocks.static_term_integral_closed(m, idx, off, 1.0, 10, 4)
    err = np.abs(power.power_basis_term(m, idx, off, 10, 4) - stable).max() / np.abs(stable).max()
    assert err < 1e-9


def test_power_basis_record() -> None:
    record = stored("measure_power_basis_conditioning")
    reference = stored("gate_galerkin_corner_reference")
    stable = {(r["cell"], r["contact"]): r["routes"]["closed"]["error"] for r in reference["rows"]}
    in_powers = {(r["cell"], r["contact"]): r["error"] for r in record["blocks"]}
    assert set(stable) == set(in_powers) == set(itertools.product(power.CELLS, power.OFFSETS))
    assert all(e < 1e-14 for e in stable.values())
    assert all(in_powers[case] > 30 * stable[case] for case in stable)
    assert len(record["one_term"]["pieces"]) == 8
    far = next(r for r in record["cause"] if (r["cell"], r["piece"]) == ("linear", "far"))
    assert set(far["errors"]) == {
        "A",
        "B",
        "C weights rounded",
        "C moments rounded",
        "local power",
        "local legendre",
    }
    errors, sums = far["errors"], far["sum_of_magnitudes"]
    assert errors["A"] > errors["B"] > errors["local power"]
    assert errors["C moments rounded"] > 10 * errors["C weights rounded"]  # the moments cost the digits
    assert sums["A"] > sums["B"] > sums["local power"] > 1.0 > 0.0
    assert len(record["marching"]["edges"]) == len(power.EDGES)
    assert len(record["marching"]["faces"]) == len(power.FACES)


def test_self_and_face_contact_are_recorded_for_both_fields() -> None:
    rows = {(r["field"], r["contact"]): r["worst"] for r in stored("audit_self_face_contact")["rows"]}
    assert {("degree two", "self"), ("degree two", "face"), ("degree one", "corner")} <= set(rows)
    assert max(rows.values()) < 1e-12
    judged = stored("audit_self_face_contact")["against_offset_reference"]
    assert {(r["field"], r["contact"]) for r in judged} == set(
        itertools.product(("degree one", "degree two"), ("self", "face"))
    )
    for r in judged:
        assert r["terms"] == 41
        assert max(r["worst_term"].values()) < 1e-13
        assert max(r["block"].values()) < 1e-14


def test_two_centre_record_shows_the_divergence_at_face_contact() -> None:
    record = {
        tuple(r["offset"]): r["orders"] for r in stored("measure_touching_multipole_series")["offsets"]
    }
    assert set(record) == {(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 1), (3, 0, 0)}
    assert all(rows[-1]["N"] == 48 for rows in record.values())
    assert record[1, 0, 0][-1]["error_60_digits"] > 1.0
    assert record[3, 0, 0][-1]["error_60_digits"] < 1e-14


def test_strain_record_holds_every_scheme_and_degree() -> None:
    record = stored("measure_derived_vs_independent_strain")
    assert record["cells"] == [2, 4, 8, 16, 32]
    assert len(record["rows"]) == 9
    assert all(len(r["errors"]) == 5 for r in record["rows"])


def test_distant_block_record_holds_every_route() -> None:
    record = stored("measure_distant_cell_blocks")
    assert {k: len(v) for k, v in record["fields"].items()} == {"linear": 32, "quadratic": 12}
    for row in itertools.chain(*record["fields"].values()):
        assert set(row["routes"]) == {"gauss", "multipole", "piecewise", "kseries"}
        assert row["routes"]["gauss"]["error"] < 1e-12


def test_the_master_integrals_have_their_hypergeometric_forms() -> None:
    record = stored("check_hypergeometric_forms")["largest_relative_difference"]
    other = record.pop("boxes, other powers")
    assert set(record) == {"edges", "arsinh and arctan", "three constants", "faces", "boxes, odd powers"}
    assert max(record.values()) < 1e-18
    assert other < 1e-11  # the reference is a quadrature


def test_box_integral_literature_agrees_and_needs_six_constants() -> None:
    record = stored("check_box_integral_literature")
    assert max(record["closed_forms"].values()) < 1e-34
    assert record["self_moment"] < 1e-34
    assert max(record["recurrences_2010"].values()) < 1e-34
    assert [r["s"] for r in record["six_constants"]] == [-1, 1, 3, 5]
    assert max(r["residual"] for r in record["six_constants"]) < 1e-34
    first = record["six_constants"][0]
    assert first["denominator"] == 15
    assert list(first["numerators"].values()) == [6, -10, 6, -12, 30, 30]


def test_the_table_of_the_phase_series_is_the_record() -> None:
    """Every error in the Supplement's table, and the terms and the bounds quoted in the paper."""
    papers = SCRIPTS.parent / "LatexPDFs" / "ExactCouplingIntegrals"
    text = (papers / "Supplement.tex").read_text()
    record = stored("measure_phase_series")
    table = text[: text.index("\\label{tab:phase}")].rsplit("\\midrule", 1)[1].split("\\bottomrule")[0]
    rows = [[c.strip(" $\n") for c in line.split("&")] for line in table.split("\\\\") if "&" in line]
    assert len(rows) == 8
    for offset, ks_h, _, *errors in rows:
        k = 1e-4 if ks_h == "10^{-4}" else float(ks_h)
        (row,) = [
            r
            for r in record["accuracy"]["degree one"]
            if r["k_S_h"] == k and str(tuple(r["offset"])).replace(" ", "") == offset
        ]
        for printed, route in zip(errors, ("plain", "phase", "gauss"), strict=True):
            want = row["errors"][route]
            if want is None:
                assert printed == "refused"
            else:
                assert float(printed.replace("\\times10^{", "e").rstrip("}")) == float(f"{want:.1e}")
    assert [blocks.phase_series_terms(k) for k in (0.0625, 0.5, 1.0, 2.0)] == [15, 25, 32, 44]
    every = [r for field in record["accuracy"].values() for r in field]
    assert max(r["errors"]["chosen"] for r in every if r["k_S_h"] <= 1.0) < 6e-15
    assert max(r["errors"]["chosen"] for r in every) < 2.35e-14
    at_switch = [r for r in record["switch"] if r["k_S_r_max"] == record["switch_at"]]
    assert len(at_switch) == 3
    assert max(max(r["plain"], r["phase"]) for r in at_switch) < 2e-15


def test_the_cost_of_the_phase_series_is_the_record() -> None:
    """An offset on its own repays its coefficients after about 60 to 100 frequencies at degree one."""
    record = stored("measure_phase_series")["cost"]["degree one"]
    repaid = [r["coefficients_phase_s"] / (r["gauss_block_s"] - r["phase_block_s"]) for r in record]
    assert 55 < min(repaid)
    assert max(repaid) < 100
    assert max(r["phase_block_s"] for r in record) < 1e-3
