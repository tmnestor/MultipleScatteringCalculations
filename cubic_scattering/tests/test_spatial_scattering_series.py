"""The scattering series in space (note ``spatial_scattering_series``): its record, recomputed, says what the note says."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_spatial_scattering_series as css  # noqa: E402


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(css.OUT.read_text())


def test_point_term_is_the_mean_over_directions():
    got = css.local_tensor()
    assert got["P0_against_closed_form"] < 1e-13
    assert got["spread_over_directions_lambda"] < 1e-13  # bulk: no 1 / r^3 part
    assert got["spread_over_directions_shear"] > 0.1  # shear: there is one


def test_kernel_in_space_has_no_mean_and_falls_as_the_cube():
    got = css.kernel_in_space()
    assert got["mean_over_directions"] < 1e-13
    assert got["dilatation_of_an_isotropic_source"] < 1e-13
    assert got["ratio_at_twice_the_distance_times_8"] == pytest.approx(1.0, rel=1e-10)


def test_space_and_wavenumbers_give_the_same_second_term(record):
    rows = css.by_separation()
    assert max(r["against_the_wavenumbers"] for r in rows) < 1e-8
    for new, old in zip(rows, record["by_separation"], strict=True):
        np.testing.assert_allclose(new["share_within_reach"], old["share_within_reach"], rtol=1e-9)
    assert rows[0]["point_share"] == pytest.approx(1.0, abs=1e-10)  # a sphere: the point term is everything
    assert rows[2]["point_share"] == pytest.approx(0.856, abs=1e-3)


def test_parameters_that_absorb_the_point_term_on_the_exact_sphere(record):
    got = css.sphere_derivatives()
    for name, row in got.items():
        np.testing.assert_allclose(row, record["second_over_first_derivative"][name], rtol=1e-4)
    # the moduli keep the point term, 2 kappa0 / M_P and 2 mu0 / (mu0 + zeta0)
    assert got["kappa"][0] == pytest.approx(2 * css.KAPPA0 / css.MP, rel=2e-3)
    assert got["mu"][0] == pytest.approx(2 * css.MU0 / (css.MU0 + css.ZETA0), rel=2e-3)
    for name in ("1/(kappa + 4 mu0/3)", "1/(mu + zeta0)", "rho"):  # only waves are left: (k_S a)^2
        assert got[name][0] < 2e-3
        assert got[name][1] / got[name][0] == pytest.approx(4.0, rel=0.02)


def test_bulk_modulus_leaves_nothing_for_any_shape():
    for row in css.spheroids():
        assert abs(row["lambda"]["left_by_the_balls"]) < 1e-12
    left = {r["aspect"]: r["mu"] for r in css.spheroids()}
    assert left[0.2]["left_by_the_balls"] == pytest.approx(0.144, abs=1e-3)
    assert abs(left[0.001]["left_by_the_layers"]) < 3e-3
