"""The body across the interface in both codes (comparison/specfem): the same problem on both sides, and the arithmetic of the verdict."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in ("scripts", "comparison/specfem"):
    sys.path.insert(0, str(ROOT / extra))

import compare_body  # noqa: E402
import make_case  # noqa: E402
import solve_body  # noqa: E402

from cubic_scattering import interface_receivers as rec  # noqa: E402
from cubic_scattering import interface_solver as iso  # noqa: E402


@pytest.fixture
def config() -> dict:
    return make_case.load()


def test_the_cells_hold_the_whole_body_on_every_grid(config):
    body = config["cases"]["body"]["body"]
    for n in (12, 18, 24):
        grid, scale = solve_body.grid_of(config, n), n * solve_body.H / 1.2
        lo = (grid.centres - grid.h).min(axis=0) + [0.0, grid.h, grid.h]
        hi = (grid.centres + grid.h).max(axis=0) + [0.0, grid.h, grid.h]
        want = scale * np.array(body["half_axes"])[[2, 0, 1]] / 1e3
        np.testing.assert_allclose(hi, want, rtol=1e-12)
        np.testing.assert_allclose(lo, -want, rtol=1e-12)
        assert len(grid.idx) == n * n * (2 * n // 3)


def test_the_profile_is_that_of_the_fortran_model(config):
    """f = 1 in the core, 0 at the surface and half way at the middle of the shell, along each axis of SPECFEM3D."""
    body = config["cases"]["body"]["body"]
    for axis, first in ((0, 1), (1, 2), (2, 0)):  # x, y, z of SPECFEM3D are the axes 1, 2, 0 of the solver
        x = np.zeros((4, 3))
        x[:, first] = np.array([0.4, 0.75, 1.0, 1.2]) * body["half_axes"][axis] / 1e3
        x[:, 1:] -= solve_body.H
        np.testing.assert_allclose(solve_body.smooth_body(x, body, 1.0), [1.0, 0.5, 0.0, 0.0], atol=1e-12)


def test_the_receivers_are_clear_of_the_body(config):
    case = config["cases"]["body"]
    points = np.abs(np.array(config["receivers"][case["receivers"]], dtype=float))
    gap = np.maximum(points - np.array(case["body"]["half_axes"]), 0.0)
    assert np.linalg.norm(gap, axis=1).min() >= 300.0
    assert points[:, 2].min() >= 600.0


def test_the_answer_does_not_depend_on_the_scale(config, monkeypatch):
    """A weak body, its field taken from the incident wave without a solve: the scaling, the shift of the centre and the order of the axes
    must leave the same scattered displacement on two grids."""
    config["cases"]["body"]["body"].update(dlambda=8.0e6, dmu=8.0e6, drho=0.3)

    class Couplings:
        def __init__(self, n):
            self.grid = solve_body.grid_of(config, n)

    def once(c, omega, graded, kx, ky, wave, p, r, operator, tol):
        delta = iso.cell_contrasts(c.grid, omega, graded, 1)
        centre = rec.reference_field(c.grid, omega, kx, ky, wave, c.grid.centres)
        psi = np.zeros((len(centre), 4, 9), dtype=complex)
        psi[:, 0] = centre
        step = 1e-4 * c.grid.h
        for a in range(3):
            shift = np.eye(3)[a] * step
            up, down = (
                rec.reference_field(c.grid, omega, kx, ky, wave, c.grid.centres + s * shift)
                for s in (1, -1)
            )
            psi[:, 1 + a] = (up - down) / (2 * step) * c.grid.h
        return iso.InterfaceResult(c.grid, omega, delta, psi, psi, 1, 1), 0

    monkeypatch.setattr(iso, "MatrixFreeOperator", lambda *_, **__: None)
    monkeypatch.setattr(iso, "solve_interface_gmres", once)
    near = rec.scattered_field
    monkeypatch.setattr(rec, "scattered_field", lambda res, points: near(res, points, tol=1e-4))
    frequency = config["frequencies"][0]
    config["receivers"]["around"] = [[-900, 600, 1500]]
    a, b = (solve_body.scattered(Couplings(n), config, n, frequency)[0] for n in (6, 12))
    assert np.linalg.norm(a - b) < 0.03 * np.linalg.norm(b)


def test_errors_put_in_are_the_errors_found():
    rng = np.random.default_rng(3)
    shape = (3, 8, 3)
    true, e_step, e_mesh, e_far, e_own = (
        rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(5)
    )
    unit = compare_body.size(true)[:, None, None]
    e_step, e_mesh, e_far, e_own = (
        e / compare_body.size(e)[:, None, None] * unit for e in (e_step, e_mesh, e_far, e_own)
    )

    def theirs(mesh, step, far):
        return true + 1e-2 * (step / 0.002) ** 2 * e_step + mesh * e_mesh + far * e_far

    runs = {
        ("body", 48, 0.002): theirs(4e-3, 0.002, 1e-3),
        ("body", 64, 0.002): theirs(0.0, 0.002, 1e-3),
        ("body", 64, 0.001): theirs(0.0, 0.001, 1e-3),
        ("body-far", 72, 0.002): theirs(4e-3, 0.002, 0.0),
    }
    ours = {n: true + 0.05 * (12 / n) ** 4 * e_own for n in (12, 18, 24)}
    got = compare_body.compare(runs, ours)
    assert got["grids"] == [18, 24]
    np.testing.assert_allclose(got["specfem_mesh"], 4e-3, rtol=0.02)
    np.testing.assert_allclose(got["specfem_boundary"], 1e-3, rtol=0.02)
    np.testing.assert_allclose(got["specfem_step_extrapolated_away"], 2.5e-3, rtol=0.02)
    np.testing.assert_allclose(got["ours"], 0.05 / 16, rtol=0.02)
    assert all(got["agree"])
    ours[24] = ours[24] * (1 + 0.02)  # an error of 2 % that neither code shows in its own runs
    ours[18] = ours[18] * (1 + 0.02)
    assert not any(compare_body.compare(runs, ours)["agree"])


def test_the_incident_wave_has_unit_displacement_at_the_centre(config):
    case = config["cases"]["body"]
    grid = solve_body.grid_of(config, 6)
    omega = 2 * math.pi * config["frequencies"][0]
    kx = omega * math.sin(math.radians(case["take_off"])) / grid.above.alpha
    (_, k, d), *_ = iso.reference_waves(kx, 0.0, omega, grid.above, grid.below, "P")
    assert np.linalg.norm(d[:3]) == pytest.approx(1.0)
    assert k[0].real > 0 and k[1].real > 0  # towards the interface and along +x, as SPECFEM3D's
    assert d[0].real > 0 and d[1].real > 0  # displaced the way it goes


def test_the_stored_verdict_follows_from_the_stored_fields(config):
    rows = json.loads(compare_body.FIELDS.read_text())["runs"]
    runs = {
        (name, n, float(step)) for name in compare_body.CASES for n, step in config["cases"][name]["runs"]
    }
    theirs = {
        (r["case"], r["elements"], float(r["step"])): compare_body.complex_of(r["displacement"])
        for r in rows
    }
    assert set(theirs) == runs
    ours, stored = compare_body.our_fields(config), json.loads(compare_body.OUT.read_text())
    got = compare_body.compare(theirs, ours)
    for name in ("specfem_mesh", "specfem_boundary", "ours", "difference"):
        np.testing.assert_allclose(got[name], stored[name], rtol=1e-6)
    assert all(got["agree"])
    assert max(got["difference"]) < 1.1e-3
    assert max(got["ours"]) < 1e-3  # our own error, from two grids
    first, middle, last = (ours[n] for n in (12, 18, 24))
    ratio = compare_body.size(first - middle) / compare_body.size(middle - last)
    want = (12**-4 - 18**-4) / (18**-4 - 24**-4)  # fourth order
    assert np.all(ratio > 0.9 * want)
