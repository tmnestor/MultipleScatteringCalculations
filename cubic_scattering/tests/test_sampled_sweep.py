"""A grid's blocks over a sweep of frequencies, interpolated between Chebyshev samples."""

import json
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel.fft import canonical_blocks, solve_graded_sphere_fft
from cubic_scattering.graded_voxel.sampled_sweep import SampledBlockSweep, sample_points, store_shape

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
def sweep() -> SampledBlockSweep:
    return SampledBlockSweep(4, H, REF, _omega(0.5))


@pytest.mark.parametrize("ks_h", [1e-4, 0.01, 0.123, 0.31, 0.499, 0.5])
def test_the_blocks_are_those_of_one_frequency(sweep: SampledBlockSweep, ks_h: float) -> None:
    """Between the samples, and beyond the outermost ones at both ends of the sweep."""
    assert _worst(sweep.blocks(_omega(ks_h)), canonical_blocks(4, H, _omega(ks_h), REF)) < 1e-14


def test_a_frequency_that_is_a_sample_gives_that_sample(sweep: SampledBlockSweep) -> None:
    for omega in (sweep.nodes[0], sweep.nodes[7]):
        assert _worst(sweep.blocks(float(omega)), canonical_blocks(4, H, float(omega), REF)) == 0.0


def test_the_answers_do_not_share_memory_with_the_store(sweep: SampledBlockSweep) -> None:
    """The solver scales and extends what it is given; the store must not change under it."""
    before = sweep.values.copy()
    for omega in (_omega(0.2), float(sweep.nodes[3])):
        for block in sweep.blocks(omega).values():
            block *= 0.0
    np.testing.assert_array_equal(sweep.values, before)


def test_the_blocks_of_degree_two() -> None:
    sweep = SampledBlockSweep(3, H, REF, _omega(0.2), n_source=35, n_test=10)
    want = canonical_blocks(3, H, _omega(0.07), REF, 35, 10)
    assert _worst(sweep.blocks(_omega(0.07)), want) < 1e-14


def test_the_number_of_samples_grows_with_the_distance() -> None:
    assert [sample_points(x, 1e-14) for x in (1.7, 10.4, 24.2)] == [13, 25, 37]


def test_the_solver_gives_the_same_answer(sweep: SampledBlockSweep) -> None:
    a, b = (
        solve_graded_sphere_fft(
            _omega(0.37), 4 * H, REF, CON, 4, lambda x: 1.0 - 0.004 * float(x @ x), X, X, "P", sweep=given
        ).psi
        for given in (sweep, None)
    )
    assert np.linalg.norm(a - b) < 1e-13 * np.linalg.norm(b)


def test_what_it_was_not_made_for_is_refused(sweep: SampledBlockSweep) -> None:
    with pytest.raises(ValueError, match="outside.*Fix: build it with a larger omega_max"):
        sweep.blocks(_omega(0.51))
    with pytest.raises(ValueError, match="Fix: build SampledBlockSweep"):
        canonical_blocks(5, H, _omega(0.1), REF, sweep=sweep)
    with pytest.raises(ValueError, match="omega_max > 0"):
        SampledBlockSweep(4, H, REF, 0.0)


def test_too_much_memory_is_refused_before_the_work(sweep: SampledBlockSweep) -> None:
    assert (len(sweep.nodes), *sweep.shape) == store_shape(4, 0.5)
    with pytest.raises(ValueError, match="GB, over budget_bytes.*Fix: use distant_sweep.DistantBlockSweep"):
        SampledBlockSweep(40, H, REF, _omega(0.5))


def test_the_record_of_the_solves() -> None:
    path = Path(__file__).resolve().parents[2] / "scripts" / "measure_sampled_solves.json"
    record = json.loads(path.read_text())
    for row in record["rows"]:
        assert max(row["largest_difference_of_the_blocks"].values()) < 1e-14
    each = record["mean_whole_s"]
    assert each["sampling"] < each["quadrature"]
    assert each["series"] < each["quadrature"]
    assert abs(each["series"] / each["sampling"] - 1.0) < 0.1
    for row in record["storage"]:
        assert row["sampling_GB"] > 9.0 * row["series_GB"]
