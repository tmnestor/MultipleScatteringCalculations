"""The Galerkin far blocks as a series in the wavenumber: coefficients independent of frequency and size."""

import json
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering.effective_contrasts import ReferenceMedium
from cubic_scattering.graded_voxel import blocks

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.mark.slow
@pytest.mark.parametrize("off", [(2, 0, 0), (2, 1, -1), (3, 1, 0), (5, 4, 2)])
@pytest.mark.parametrize("ks_h", [1e-6, 0.05, 0.25, 0.5])
def test_far_series_equals_the_gauss_block(off, ks_h):
    # quadrature is linear in the kernel: the series of Gauss coefficients is the Gauss block, truncated
    h = 1.25
    omega = ks_h * REF.beta / h
    series = blocks.far_block_series(off, h, omega, REF)
    gauss = blocks.coupling_block(off, h, omega, REF)
    assert _rel(series, gauss) < 1e-12, (off, ks_h)


@pytest.mark.slow
def test_far_series_with_a_quadratic_field():
    h, omega = 1.25, 0.3 * REF.beta / 1.25
    series = blocks.far_block_series((2, 1, 0), h, omega, REF, n_source=35, n_test=10)
    gauss = blocks.coupling_block((2, 1, 0), h, omega, REF, n_source=35, n_test=10)
    assert _rel(series, gauss) < 1e-12


@pytest.mark.slow
def test_far_series_imaginary_part_follows_the_low_frequency_law():
    # Im K / k tends to its limit with an O(k^2) correction: the step 1e-5 -> 1e-4 is 100x the step
    # 1e-6 -> 1e-5 (a truncation two powers early would leave the first step at O(1))
    h, off = 1.25, (3, 1, 0)
    vals = [blocks.far_block_series(off, h, k * REF.beta / h, REF).imag / k for k in (1e-6, 1e-5, 1e-4)]
    step_small = np.linalg.norm(vals[0] - vals[1])
    step_large = np.linalg.norm(vals[1] - vals[2])
    assert 80.0 < step_large / step_small < 120.0


@pytest.mark.slow
def test_far_series_coefficients_serve_every_frequency_and_cell_size():
    blocks.far_series_coefficients.cache_clear()
    off = (2, 2, 1)
    for h in (0.5, 1.25, 4.0):
        for ks_h in (0.01, 0.2):
            omega = ks_h * REF.beta / h
            assert (
                _rel(blocks.far_block_series(off, h, omega, REF), blocks.coupling_block(off, h, omega, REF))
                < 1e-12
            )
    assert blocks.far_series_coefficients.cache_info().misses == 1


def test_far_series_rejects_touching_offsets():
    with pytest.raises(ValueError, match="touches"):
        blocks.far_block_series((1, 1, 0), 1.25, 100.0, REF)


def test_far_series_refuses_a_frequency_beyond_its_terms():
    with pytest.raises(ValueError, match="coupling_block"):
        blocks.far_block_series((9, 9, 9), 1.25, 3.0 * REF.beta / 1.25, REF)


@pytest.mark.parametrize("ks_h", [0.0625, 0.5, 2.0])
def test_the_series_without_the_phase_holds_where_the_plain_one_is_refused(ks_h: float) -> None:
    """Sixteen cells apart, k_S r up to 71: round-off at every frequency from one set of coefficients."""
    off, h = (16, 0, 0), 1.25
    omega = ks_h * REF.beta / h
    if ks_h >= 0.5:
        with pytest.raises(ValueError, match="needs more than"):
            blocks.far_block_series(off, h, omega, REF)
    series = blocks.far_block_phase_series(off, h, omega, REF)
    assert _rel(series, blocks.coupling_block(off, h, omega, REF)) < 1e-14


def test_the_terms_of_the_phase_series_do_not_grow_with_the_distance() -> None:
    assert [blocks.phase_series_terms(k) for k in (0.0625, 0.5)] == [15, 25]
    assert blocks.phase_series_terms(blocks.PHASE_SERIES_KH_MAX) <= blocks.PHASE_SERIES_T_MAX + 1


def test_the_constant_taken_out_of_the_weights_contributes_nothing() -> None:
    """r0 psi_0 + psi_1 = 1, so the second family's coefficients obey r0 B_0 + B_1 = 0: the weights of those two
    terms may be changed by any multiple of (r0, 1)."""
    offset = (4, 3, 2)
    b0, b1 = blocks.far_phase_coefficients(offset)[:2, 1]
    r0 = 2.0 * float(np.linalg.norm(offset))
    assert np.linalg.norm(r0 * b0 + b1) < 1e-13 * np.linalg.norm(b1)


@pytest.mark.parametrize("ks_h", [1e-6, 1e-4, 0.01, 0.0625, 0.15, 0.5, 1.0])
def test_the_phase_series_holds_at_every_frequency(ks_h: float) -> None:
    off, h = (4, 3, 2), 1.0
    omega = ks_h * REF.beta / h
    want = blocks.coupling_block(off, h, omega, REF)
    got = blocks.far_block_phase_series(off, h, omega, REF)
    assert _rel(got, want) < 5e-15
    # the radiation is far smaller than the block at low frequency, and is right on its own
    assert _rel(got.imag, want.imag) < 5e-15


def test_the_phase_series_refuses_what_it_cannot_reach() -> None:
    with pytest.raises(ValueError, match="touches"):
        blocks.far_block_phase_series((1, 1, 0), 1.0, 100.0, REF)
    short = np.zeros((10, 2, 4, 10, 81))
    with pytest.raises(ValueError, match="Fix: use coupling_block"):
        blocks.far_block_phase_series((4, 0, 0), 1.0, 0.5 * REF.beta, REF, coeffs=short)


def test_the_record_of_the_phase_series() -> None:
    path = Path(__file__).resolve().parents[2] / "scripts" / "measure_phase_series.json"
    record = json.loads(path.read_text())
    rows = [r for field in record["accuracy"].values() for r in field]
    assert max(r["k_S_r_max"] for r in rows) > 500.0
    assert max(r["errors"]["phase"] for r in rows) < 3e-14
    assert max(r["errors"]["phase"] for r in rows if r["k_S_h"] <= 0.5) < 5e-15
