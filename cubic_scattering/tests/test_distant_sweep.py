"""The distant blocks of a grid over a sweep of frequencies, from integrals computed once."""

import json
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel import blocks
from cubic_scattering.graded_voxel.distant_sweep import (
    STORED,
    DistantBlockSweep,
    _reduced,
    store_shape,
)
from cubic_scattering.graded_voxel.fft import canonical_blocks, solve_graded_sphere_fft

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
CON = MaterialContrast(Dlambda=2.0e9, Dmu=1.0e9, Drho=100.0)
X = np.array([1.0, 0.0, 0.0])
H = 1.25


def _omega(ks_h: float, h: float = H) -> float:
    return ks_h * REF.beta / h


def _worst(a: dict, b: dict) -> float:
    assert list(a) == list(b)
    return max(float(np.linalg.norm(a[o] - b[o]) / np.linalg.norm(b[o])) for o in b)


@pytest.fixture(scope="module")
def sweep() -> DistantBlockSweep:
    return DistantBlockSweep(5, H, REF, _omega(1.0))


def test_ten_of_the_35_derivatives_follow_from_the_others() -> None:
    """d_2^2 = Laplacian - d_0^2 - d_1^2, checked on exp(p . x): d^a gives p^a and the Laplacian p . p."""
    every = [(a, b, c) for a in range(5) for b in range(5) for c in range(5) if a + b + c <= 4]
    assert (len(every), len(STORED)) == (35, 25)
    p = np.array([0.7, -1.3, 0.4])
    for a in every:
        parts = _reduced(a)
        assert all(index in STORED for index, _ in parts)
        total = sum(c * np.prod(p ** np.array(index)) * (p @ p) ** m for (index, m), c in parts.items())
        assert total == pytest.approx(np.prod(p ** np.array(a)), rel=1e-13)


@pytest.mark.parametrize("ks_h", [1e-6, 1e-4, 0.01, 0.13, 0.47, 1.0])
def test_the_blocks_are_those_of_the_quadrature(sweep: DistantBlockSweep, ks_h: float) -> None:
    """One set of integrals and one series, from the static limit up, at a cell size other than one."""
    want = blocks.coupling_blocks_far_lattice(5, H, _omega(ks_h), REF)
    assert _worst(sweep.blocks(_omega(ks_h)), want) < 5e-15


def test_the_blocks_of_degree_two() -> None:
    sweep = DistantBlockSweep(3, H, REF, _omega(0.5), n_source=35, n_test=10)
    for ks_h in (0.05, 0.5):
        want = blocks.coupling_blocks_far_lattice(3, H, _omega(ks_h), REF, 35, 10)
        assert _worst(sweep.blocks(_omega(ks_h)), want) < 5e-15


def test_threads_change_nothing() -> None:
    one, two = (DistantBlockSweep(4, H, REF, _omega(0.5), workers=w) for w in (1, 2))
    np.testing.assert_array_equal(one.integrals, two.integrals)


def test_the_solver_gives_the_same_answer() -> None:
    radius, n = 10.0, 4
    h = radius / n
    omega = _omega(0.5, h)
    distant = DistantBlockSweep(n, h, REF, omega)
    with_it, without = (
        canonical_blocks(n, h, omega, REF, sweep=given)
        for given in (distant, None)
    )  # fmt: skip
    assert _worst(with_it, without) < 1e-14
    a, b = (
        solve_graded_sphere_fft(
            omega, radius, REF, CON, n, lambda x: 1.0 - 0.004 * float(x @ x), X, X, "P", sweep=given
        ).psi
        for given in (distant, None)
    )
    assert np.linalg.norm(a - b) < 1e-13 * np.linalg.norm(b)


def test_what_it_was_not_made_for_is_refused(sweep: DistantBlockSweep) -> None:
    with pytest.raises(ValueError, match="outside.*Fix: build it with a larger omega_max"):
        sweep.blocks(_omega(1.1))
    with pytest.raises(ValueError, match="outside"):
        sweep.blocks(0.0)
    with pytest.raises(ValueError, match="Fix: build DistantBlockSweep"):
        canonical_blocks(5, 2.0 * H, _omega(0.1), REF, sweep=sweep)
    with pytest.raises(ValueError, match="Fix: build DistantBlockSweep"):
        canonical_blocks(4, H, _omega(0.1), REF, sweep=sweep)
    with pytest.raises(ValueError, match="n_sub >= 3"):
        DistantBlockSweep(2, H, REF, 100.0)
    with pytest.raises(ValueError, match="omega_max > 0"):
        DistantBlockSweep(4, H, REF, 0.0)


def test_too_much_memory_is_refused_before_the_work(sweep: DistantBlockSweep) -> None:
    with pytest.raises(ValueError, match="4.5 GB, over budget_bytes.*Fix: solve without a sweep object"):
        DistantBlockSweep(24, H, REF, _omega(0.5), n_source=35, n_test=10)
    # the size that is checked is the size that is taken
    assert sweep.integrals.shape == store_shape(5, 1.0)
    with pytest.raises(ValueError, match="over budget_bytes"):
        DistantBlockSweep(5, H, REF, _omega(1.0), budget_bytes=sweep.nbytes - 1)


def test_the_record_of_the_sweeps() -> None:
    """Four routes give the same blocks. Over a long sweep the series beats the quadrature, and sampling both."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "measure_sweep_routes.json"
    record = json.loads(path.read_text())
    assert [(g["n_sub"], g["n_test"]) for g in record["grids"]] == [(6, 4), (10, 4), (14, 4), (6, 10)]
    for grid in record["grids"]:
        for row in (grid["narrow"], grid["wide"]):
            assert max(row["largest_difference"].values()) < 1e-14
            long = row["totals_s"]["1024"]
            assert long["sampling"] < long["series"] < long["mixed"] < long["quadrature"]
            assert row["stored_MB"]["series"] < row["stored_MB"]["sampling"]


def test_the_points_the_touching_blocks_need() -> None:
    """Ten points per axis are enough in the narrow sweep and leave 3e-13 in the wide one; twelve are enough there."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "check_touching_points.json"
    rows = json.loads(path.read_text())["rows"]
    worst = {
        (k, p): max(r["errors"][p] for r in rows if r["k_S_h"] == k)
        for k in (0.0625, 0.5)
        for p in ("10", "12")
    }
    assert worst[0.0625, "10"] < 1e-14
    assert 2.5e-13 < worst[0.5, "10"] < 3.5e-13
    assert worst[0.5, "12"] < 1e-14
