"""Constant cells with their leading error taken out (scripts/measure_corrected_constant_cells.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering import MaterialContrast
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import measure_corrected_constant_cells as cells  # noqa: E402
import measure_error_from_fields as fields  # noqa: E402

OMEGA = 2.0 * cells.REF.beta / cells.RADIUS
STRONG = MaterialContrast(8 * cells.CONTRAST.Dlambda, 8 * cells.CONTRAST.Dmu, 8 * cells.CONTRAST.Drho)
SMOOTH = ("ka2_scale1", "ka2_scale8", "ka2_scale32", "ka2_scale-7", "ka4_scale8")


@pytest.fixture(scope="module")
def body() -> cells.Sphere:
    return cells.Sphere(6, OMEGA, STRONG)


def test_the_plain_scheme_is_the_package_solver(body: cells.Sphere) -> None:
    psi = body.solve(body.plain, body.wave(cells.X, cells.X, "P"))
    want = solve_graded_sphere_fft(
        OMEGA, cells.RADIUS, cells.REF, STRONG, 6, fields.profile, cells.X, cells.X, "P", p=0, r=0
    )
    assert np.array_equal(want.grid_idx, body.grid)
    scale = np.abs(want.psi[:, 0]).max(axis=0) + 1e-3 * np.abs(want.psi[:, 0, 3:]).max()
    assert np.max(np.abs(psi - want.psi[:, 0]) / scale) < 1e-4


def test_one_solve_for_all_observers_is_one_for_each(body: cells.Sphere) -> None:
    """The reciprocity on which moving the error to the side of the source rests."""
    psi = body.solve(body.plain, body.wave(cells.X, cells.X, "P"))
    lost = body.correction(psi)
    d, t = np.array([0.6, 0.8, 0.0]), np.array([-0.8, 0.6, 0.0])
    observer = body.wave(-d, t, "S")
    chi = body.solve(body.plain, observer) * cells.REVERSED
    more = body.solve(body.plain, body.scattered(lost))
    deferred = body.paired(observer * cells.REVERSED, lost + body.plain(more))
    assert abs(deferred) > 0.0
    assert abs(body.paired(chi, lost) - deferred) < 1e-8 * abs(deferred)


def test_the_local_operators_are_the_static_ones() -> None:
    """tau : Gamma(e_j) : tau for a shear and a normal stress, in the package's entries and as tensors."""
    for tau, entries in (
        (np.diag([1.0, 2.0, -0.5]), [1.0, 2.0, -0.5, 0.0, 0.0, 0.0]),
        (np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), [0.0, 0.0, 0.0, 0.0, 0.0, 2.0]),
    ):
        s = np.concatenate([np.zeros(3), entries])
        for j, g in enumerate(cells.local_operators()):
            want = np.einsum("ab,abcd,cd", tau, fields.gamma(np.eye(3)[j]), tau)
            assert s @ (cells.W * (g @ s)) == pytest.approx(want, abs=1e-25)


def test_a_uniform_field_in_the_uniform_core_loses_nothing() -> None:
    body = cells.Sphere(12, OMEGA, STRONG)
    inner = (
        np.abs(body.centres).max(axis=1) < body.h * 1.01
    )  # these eight and their neighbours lie in the core
    got = body.correction(np.ones((len(body.f), 9), dtype=complex))
    assert inner.sum() == 8
    assert np.abs(got[inner]).max() < 1e-12 * np.abs(got).max()


@pytest.mark.parametrize("name", SMOOTH)
def test_the_record_in_a_smooth_body(name: str) -> None:
    """Second order without the correction and fourth with it, for a few more products at most."""
    rows = json.loads((SCRIPTS / f"measure_corrected_constant_cells_{name}.json").read_text())["rows"]
    assert rows[0]["adjoint_less_deferred"] < 1e-9
    a, b = rows[-2:]
    step = np.log(b["n"] / a["n"])
    assert np.log(a["plain"] / b["plain"]) / step == pytest.approx(2.0, abs=0.05)
    for key in ("built_in", "deferred"):
        assert np.log(a[key] / b[key]) / step == pytest.approx(4.0, abs=0.25)
    assert b["built_in"] < b["plain"] / 70
    assert b["built_in_products"] <= b["plain_products"] + 6


@pytest.mark.parametrize("name", ["ka2_scale1_sharp", "ka2_scale8_sharp"])
def test_the_record_at_a_sharp_surface(name: str) -> None:
    """The order is not restored there, and the correction does no harm."""
    rows = json.loads((SCRIPTS / f"measure_corrected_constant_cells_{name}.json").read_text())["rows"]
    assert all(r["built_in"] < r["plain"] for r in rows)
    order = np.log(rows[-2]["built_in"] / rows[-1]["built_in"]) / np.log(rows[-1]["n"] / rows[-2]["n"])
    assert order == pytest.approx(1.0, abs=0.15)
