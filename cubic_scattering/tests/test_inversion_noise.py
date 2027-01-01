"""The error bars over repeated draws of the noise (scripts/measure_inversion_noise.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import measure_inversion_noise as noise
import measure_inversion_outline as outline

RNG = np.random.default_rng(6)


def test_the_summary_tells_the_lasting_error_from_the_noise():
    sd = np.full((200, 300), 0.5)
    lasting = 0.3 * np.where(np.arange(300) % 2, 1.0, -1.0)
    got = noise.summary(lasting + 0.4 * RNG.normal(size=sd.shape), sd)
    assert got["rms_error_the_same_for_all"] == pytest.approx(0.3, abs=0.005)
    assert got["rms_error_that_changes_with_the_noise"] == pytest.approx(0.4, abs=0.005)
    assert got["mean_square_of_error_over_sd"][0] == pytest.approx(1.0, abs=0.03)
    assert got["mean_square_of_error_over_sd"][1] == pytest.approx(
        np.std(np.square(got["error_over_sd_by_draw"]), ddof=1) / np.sqrt(200)
    )


def test_the_summary_finds_no_lasting_error_in_noise_alone():
    got = noise.summary(RNG.normal(size=(200, 300)), np.ones((200, 300)))
    assert got["rms_error_the_same_for_all"] < 0.03
    assert got["within_two"][0] == pytest.approx(0.9545, abs=0.005)


def test_the_parts_sum_to_the_error():
    grid = outline.grid_of(4, 4, 0.8)
    j = RNG.normal(size=(150, 81))
    truth, off, draw = RNG.normal(size=(27, 3)), 0.2 * RNG.normal(size=150), RNG.normal(size=150)
    ws = np.stack([outline.START, outline.START + 0.1])
    got = noise.parts(grid, j, truth, {"grid": off, "noise": draw}, ws)
    seen = noise.seen_from(j, j @ truth.ravel() + off + draw)
    whole = np.mean([outline.at(grid, seen, w).mean for w in ws], axis=0) - truth.ravel()
    np.testing.assert_allclose(sum(got.values()), whole, atol=1e-10)
