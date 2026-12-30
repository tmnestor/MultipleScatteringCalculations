"""The neighbour correction of the solver: constant cells of fourth order (graded_voxel/neighbour_correction.py)."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering import MaterialContrast
from cubic_scattering.graded_voxel.farfield import graded_far_field
from cubic_scattering.graded_voxel.fft import (
    _orbit_arrays,
    canonical_transformed_kernel,
    solve_graded_sphere_fft,
)
from cubic_scattering.graded_voxel.neighbour_correction import NeighbourCorrection
from cubic_scattering.sphere_scattering_fft import fast_odd_size

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import measure_corrected_constant_cells as cells  # noqa: E402
import measure_corrected_solver_times as times  # noqa: E402
import measure_error_from_fields as fields  # noqa: E402

OMEGA = 2.0 * cells.REF.beta / cells.RADIUS
STRONG = MaterialContrast(8 * cells.CONTRAST.Dlambda, 8 * cells.CONTRAST.Dmu, 8 * cells.CONTRAST.Drho)


def _solve(n: int, corrected: bool, p: int = 0):
    return solve_graded_sphere_fft(
        OMEGA, cells.RADIUS, cells.REF, STRONG, n, fields.profile, cells.X, cells.X, "P", p=p, r=p,
        gmres_tol=1e-9, neighbour_correction=corrected,
    )  # fmt: skip


def test_the_source_is_that_of_the_faces() -> None:
    """The sum over neighbours against the sum over faces of the script, on random states."""
    body = cells.Sphere(8, OMEGA, STRONG)
    rng = np.random.default_rng(3)
    psi = rng.normal(size=(len(body.f), 9)) + 1j * rng.normal(size=(len(body.f), 9))
    got = NeighbourCorrection(body.grid, body.f[:, None, None] * body.d0, cells.REF).source(psi)
    want = body.correction(psi)
    assert np.abs(got - want).max() < 1e-13 * np.abs(want).max()


def test_the_solver_gives_the_error_of_the_script() -> None:
    exact, dirs, tangents = cells.exact_amplitudes(2.0, 8.0)
    record = json.loads((SCRIPTS / "measure_corrected_constant_cells_ka2_scale8.json").read_text())["rows"]
    want = {row["n"]: row for row in record}
    for corrected, key in ((False, "plain"), (True, "built_in")):
        u = sum(graded_far_field(_solve(12, corrected), dirs, cells.FAR, cells.X, cells.X, "P"))
        u = u * 4 * np.pi * cells.REF.rho * cells.FAR
        both = np.stack(
            [np.sum(u * dirs, 1) * cells.REF.alpha**2, np.sum(u * tangents, 1) * cells.REF.beta**2]
        )
        both = both * np.exp(-1j * OMEGA * cells.FAR / np.array([cells.REF.alpha, cells.REF.beta]))[:, None]
        error = np.abs(both - exact).max() / np.abs(exact).max()
        assert error == pytest.approx(want[12][key], rel=0.02)


def test_the_result_carries_the_added_source() -> None:
    assert _solve(4, False).neighbour_source is None
    result = _solve(4, True)
    again = NeighbourCorrection(result.grid_idx, result.delta[:, 0], cells.REF).source(result.psi[:, 0])
    assert np.array_equal(result.neighbour_source, again)


def test_it_is_refused_for_cells_that_are_not_constant() -> None:
    with pytest.raises(ValueError, match="constant cells") as caught:
        _solve(4, True, p=1)
    for part in ("Where:", "Should look like:", "Fix:"):
        assert part in str(caught.value)


def test_the_size_of_the_stored_kernel() -> None:
    for n, degree, na, nc in ((4, 0, 1, 1), (4, 1, 4, 10), (3, 2, 10, 35)):
        n_eff = (fast_odd_size(2 * n - 1) + 1) // 2
        blocks = {key: np.zeros((na, nc, 9, 9), dtype=complex) for key in _orbit_arrays(n_eff)[3]}
        kernel = canonical_transformed_kernel(blocks, n_eff, na, nc, np.complex128, None)
        assert kernel.nbytes == times.kernel_bytes(n, degree)


def _line(slope: float, at_one: float, errors: tuple[float, ...]) -> list[dict]:
    return [{"error": e, "seconds": at_one * e**-slope} for e in errors]


def test_where_one_cost_overtakes_another() -> None:
    """Costs e^-1 and 100 e^-1/2 meet at e = 1e-4."""
    errors = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
    found = times.overtaken(_line(1.0, 1.0, errors), _line(0.5, 100.0, errors), "seconds")
    assert found["measured"] == pytest.approx(1e-4, rel=0.05) and "extrapolated" not in found
    found = times.overtaken(_line(1.0, 1.0, errors[:3]), _line(0.5, 100.0, errors[:3]), "seconds")
    assert found["extrapolated"] == pytest.approx(1e-4, rel=1e-6) and "measured" not in found
    found = times.overtaken(_line(0.5, 1.0, errors), _line(1.0, 100.0, errors), "seconds")
    assert "measured" not in found and "extrapolated" not in found


def test_the_record_of_times() -> None:
    """What the notes quote of the four kinds of cell."""
    record = json.loads((SCRIPTS / "measure_corrected_solver_times.json").read_text())["contrasts"]
    weak, strong = (c["at_equal_error"] for c in record)
    for some, factor in ((weak, 2.0), (strong, 4.0)):
        for got in some.values():
            if got["linear"] and got["corrected"]:
                assert got["corrected"]["kernel_MB"] < got["linear"]["kernel_MB"] / 10
                assert got["corrected"]["seconds"] < got["linear"]["seconds"]
        assert factor * some["0.0001"]["corrected"]["seconds"] < some["0.0001"]["linear"]["seconds"]
        for got in some.values():
            if got["quadratic"] and got["corrected"] and "peak_MB" in got["corrected"]:
                assert got["corrected"]["peak_MB"] < got["quadratic"]["peak_MB"]
    over_weak, over_strong = (c["overtaken"]["seconds"] for c in record)
    assert 4e-7 < over_weak["measured"] < 1e-6
    assert "measured" not in over_strong and over_strong["ratio_there"] > 2.0
    assert record[0]["overtaken"]["solve_s"]["measured"] == pytest.approx(1.5e-6, rel=0.1)
    for c in record:  # sixth order, and the exact field still below it
        a, b = c["rows"]["quadratic"][-2:]
        assert 5.3 < np.log(a["error"] / b["error"]) / np.log(b["n"] / a["n"]) < 6.2


def _paper_rows(label: str) -> list[list[str]]:
    text = (SCRIPTS.parent / "LatexPDFs/PolynomialVoxelError/PolynomialVoxelError.tex").read_text()
    body = text.split(rf"\label{{{label}}}")[1].split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
    lines = [line for line in body.replace(r"\midrule", "").splitlines() if "&" in line]
    return [[c.strip(" $") for c in line.replace(r"\\", "").split("&")] for line in lines]


def _number(cell: str) -> float:
    return float(re.sub(r"(?:([\d.]+)\\times)?10\^\{(-?\d+)\}", lambda m: f"{m[1] or 1}e{m[2]}", cell))


def test_the_table_of_errors_in_the_paper_is_the_record() -> None:
    names = {
        "weak": "ka2_scale1",
        "eight": "ka2_scale8",
        "strong": "ka2_scale32",
        "softer": "ka2_scale-7",
        "short": "ka4_scale8",
    }
    rows = _paper_rows("tab:neighbour")
    assert len(rows) == len(names)
    for (ka, scale, plain, order, products, corrected, order_c, products_c, linear), (short, name) in zip(
        rows, names.items(), strict=True
    ):
        record = json.loads((SCRIPTS / f"measure_corrected_constant_cells_{name}.json").read_text())
        last = record["rows"][-1]
        scheme = json.loads((SCRIPTS / f"measure_error_from_fields_{name}.json").read_text())["scheme"]
        want = next(r["relative_error"] for r in scheme if (r["p"], r["n"]) == (1, 24))
        assert (float(ka), float(scale), last["n"], 9 * last["cells"]) == (
            record["ka_s"],
            record["scale"],
            32,
            177840,
        )
        assert (order, order_c) == (
            f"\\ord{{neighbour-{short}-plain:24-32}}",
            f"\\ord{{neighbour-{short}-corrected:24-32}}",
        )
        assert (int(products), int(products_c)) == (last["plain_products"], last["built_in_products"])
        got = [_number(c) for c in (plain, corrected, linear)]
        assert got == [float(f"{x:.1e}") for x in (last["plain"], last["built_in"], want)]


def test_the_table_of_costs_in_the_paper_is_the_record() -> None:
    record = {
        c["scale"]: c["at_equal_error"]
        for c in json.loads((SCRIPTS / "measure_corrected_solver_times.json").read_text())["contrasts"]
    }
    rows = _paper_rows("tab:neighbourcost")
    assert len(rows) == 7
    scale = 0.0
    for first, error, *entries in rows:
        scale = float(first) if first else scale
        got = record[scale][f"{_number(error):g}"]
        ways = [got[way] or {} for way in ("corrected", "linear", "quadratic")]
        want = [w.get("seconds") for w in ways] + [
            w["peak_MB"] / 1e3 if "peak_MB" in w else None for w in ways
        ]
        for cell, value in zip(entries, want, strict=True):
            assert (cell == "--") == (value is None)
            if value is not None:
                assert float(cell) == pytest.approx(
                    value, abs=0.005 if value < 1 and "." in cell and len(cell) > 3 else 0.051
                )
