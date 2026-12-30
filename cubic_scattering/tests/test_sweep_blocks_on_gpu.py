"""The check of a sweep's blocks on a GPU (scripts/check_sweep_blocks_on_gpu.py): on the CPU here, and its record."""

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check_sweep_blocks_on_gpu as gpu  # noqa: E402

from cubic_scattering.graded_voxel import fft  # noqa: E402

CPU = torch.device("cpu")


def _solved(n_sub: int):
    h = gpu.RADIUS / n_sub
    omega = 0.4 * gpu.REF.beta / h
    x = gpu.INCIDENT
    cpu = fft.solve_graded_sphere_fft(
        omega, gpu.RADIUS, gpu.REF, gpu.CONTRAST, n_sub, gpu.profile, x, x, "P"
    )
    return h, omega, cpu, fft.canonical_blocks(n_sub, h, omega, gpu.REF)


def test_the_torch_solve_is_the_solver_and_sees_a_wrong_block() -> None:
    h, omega, cpu, blocks = _solved(3)
    series = gpu.DistantBlockSweep(3, h, gpu.REF, omega)
    formed = dict(zip(series.offsets, gpu.DeviceSeries(series, CPU).blocks(omega).numpy(), strict=True))
    assert max(gpu.difference(formed[o], blocks[o]) for o in formed) < 1e-14
    _, record = gpu.device_solve({**blocks, **formed}, cpu, 3, CPU)
    assert record["difference_from_the_cpu_solver"] < 1e-10
    wrong = {**blocks, (2, 0, 0): 1.001 * blocks[(2, 0, 0)]}
    assert gpu.device_solve(wrong, cpu, 3, CPU)[1]["difference_from_the_cpu_solver"] > gpu.SOLVE_TOL


def test_the_record_is_of_a_gpu_and_within_tolerance() -> None:
    record = json.loads((SCRIPTS / "check_sweep_blocks_on_gpu.json").read_text())
    assert record["machine"]["gpu"]
    assert record["passed"] is True
    assert record["cells_across"] == gpu.CELLS
    assert [row["k_S_h"] for row in record["rows"]] == [f * gpu.KS_H for f in gpu.FRACTIONS]
    assert gpu.failures(record) == []


@pytest.mark.parametrize("value", [1.0, float("nan")])
def test_a_bad_number_is_reported(value: float) -> None:
    record = json.loads((SCRIPTS / "check_sweep_blocks_on_gpu.json").read_text())
    bad = copy.deepcopy(record)
    bad["rows"][1]["largest_difference_from_numpy"] = value
    bad["rows"][2]["solves"]["series"]["difference_from_the_cpu_solver"] = value
    assert len(gpu.failures(bad)) == 2
