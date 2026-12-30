#!/usr/bin/env python3
"""The blocks of a sweep formed on a GPU, and whole solves there with the blocks of each route.

``graded_voxel.distant_sweep`` and ``graded_voxel.sampled_sweep`` work on the CPU, as does the solver that takes
their blocks. This checks that nothing in them prevents the work being done on a GPU in double precision. The graded
sphere of the paper, cells of degree one, at three frequencies of a sweep up to k_S h = 0.5:

    blocks   the sums of ``DistantBlockSweep.blocks`` on the device, against the same sums by NumPy and against the
             quadrature of ``fft.canonical_blocks``;
    solves   the system of ``fft.solve_graded_sphere_fft`` with the kernel, the products and GMRES on the device,
             the blocks from the quadrature, the series (summed on the device) and the sampling, against that solver.

The integrals of the series, the samples and the transform of the kernel are made on the CPU. The product is the
plain one, with the kernel at every wavenumber (1 GB at 14 cells across); its times are not those of a tuned solver.

Run on a GPU:   python scripts/check_sweep_blocks_on_gpu.py --device cuda
A trial:        python scripts/check_sweep_blocks_on_gpu.py --device cpu --cells 5
On cuda it writes check_sweep_blocks_on_gpu.json beside this script; a trial on the CPU writes nothing.
"""

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gate_sphere_cell_average_vs_mie import CONTRAST, REF  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS, profile  # noqa: E402
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.graded_voxel import fft  # noqa: E402
from cubic_scattering.graded_voxel.basis import source_expansion  # noqa: E402
from cubic_scattering.graded_voxel.blocks import (  # noqa: E402
    _far_component_order,
    phase_series_terms,
    phase_series_weights,
)
from cubic_scattering.graded_voxel.distant_sweep import STORED, DistantBlockSweep, _block_table  # noqa: E402
from cubic_scattering.graded_voxel.sampled_sweep import SampledBlockSweep  # noqa: E402
from cubic_scattering.graded_voxel.solver import GradedVoxelResult  # noqa: E402
from cubic_scattering.torch_gmres import torch_gmres  # noqa: E402

CELLS = 14
KS_H = 0.5
FRACTIONS = (1 / 256, 0.45, 1.0)
INCIDENT = np.array([1.0, 0.0, 0.0])
#: the most the blocks may differ, and the solutions, and the residual of a solve
BLOCK_TOL, SOLVE_TOL, RESIDUAL_TOL = 1e-13, 1e-9, 1e-11


def to_device(a: NDArray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


def difference(a: NDArray, b: NDArray) -> float:
    """|a - b| / |b|, by sums and not by a BLAS."""
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2)))


def timed[R](device: torch.device, work: Callable[[], R]) -> tuple[R, float]:
    """The result of ``work`` and its time, the device's queue empty before and after."""

    def wait() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    wait()
    start = time.perf_counter()
    out = work()
    wait()
    return out, time.perf_counter() - start


class DeviceSeries:
    """``DistantBlockSweep.blocks`` at degree one, with the stored integrals and the sums on a device."""

    def __init__(self, sweep: DistantBlockSweep, device: torch.device) -> None:
        self.sweep, self.device = sweep, device
        self.integrals = to_device(sweep.integrals, device)
        keys, table = _block_table()
        self.field, self.index = (to_device(np.array(k), device) for k in zip(*keys, strict=True))
        scale = sweep.h**5 / (4.0 * np.pi * sweep.ref.mu) * sweep.h ** (-_far_component_order())
        self.table = to_device(table * scale[:, None], device)

    def blocks(self, omega: float) -> torch.Tensor:
        """The blocks (offset, 4, 10, 9, 9), in the order of ``sweep.offsets``."""
        s = self.sweep
        ks_h, kp_h = omega / s.ref.beta * s.h, omega / s.ref.alpha * s.h
        n_t = min(phase_series_terms(ks_h, s.tol), self.integrals.shape[1])
        g_s, g_p, b = phase_series_weights(ks_h, kp_h, s.r0, n_t)
        slow = (kp_h / ks_h) ** 2
        fields = np.stack(
            [g_s, -(ks_h**2) * g_s, b, slow * g_p - g_s, ks_h**2 * g_s - slow * kp_h**2 * g_p], axis=1
        )
        weights = to_device(np.stack([fields.real, fields.imag], axis=1), self.device)
        n_o = len(s.offsets)
        sums = weights.reshape(n_o, 10, n_t) @ self.integrals[:, :n_t].reshape(n_o, n_t, -1)
        parts = self.table @ sums.reshape(n_o, 2, 5, len(STORED), -1)[:, :, self.field, self.index]
        return torch.complex(parts[:, 0], parts[:, 1]).transpose(1, 2).reshape(n_o, 4, 10, 9, 9)


def device_solve(
    canonical: dict, cpu: GradedVoxelResult, n_sub: int, device: torch.device
) -> tuple[NDArray, dict]:
    """The system that ``cpu`` solves, with the blocks ``canonical``, solved on the device: the state and a record."""
    n, n_p, h = len(cpu.centres), 2 * n_sub - 1, cpu.h
    kernel = to_device(fft.transformed_kernel(canonical, n_sub, 4, 10), device)
    kernel = kernel.reshape(36, 90, -1).permute(2, 0, 1).contiguous()
    cells = np.array([source_expansion(d, 4) for d in cpu.delta])
    gram = fft.gram_test(h, 4)
    inverse = to_device(fft._block_jacobi(gram, canonical[(0, 0, 0)], cells), device)
    e, m = to_device(cells, device), to_device(gram.astype(complex), device)
    i, j, k = to_device(cpu.grid_idx.astype(np.int64), device).unbind(1)

    def product(x: torch.Tensor) -> torch.Tensor:
        psi = x.reshape(n, 4, 9)
        grid = torch.zeros(n_p, n_p, n_p, 90, dtype=torch.complex128, device=device)
        grid[i, j, k] = torch.einsum("ncbij,nbj->nci", e, psi).reshape(n, 90)
        y = kernel @ torch.fft.fftn(grid, dim=(0, 1, 2)).reshape(-1, 90, 1)
        y = torch.fft.ifftn(y.reshape(n_p, n_p, n_p, 36), dim=(0, 1, 2))[i, j, k]
        return (torch.einsum("ab,nbi->nai", m, psi).reshape(n, 36) - y).ravel()

    def precondition(x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nij,nj->ni", inverse, x.reshape(n, 36)).ravel()

    q = cpu.omega / cpu.ref.alpha
    amplitude = np.concatenate(
        [INCIDENT.astype(complex), fft._plane_wave_strain_voigt(INCIDENT, INCIDENT, q)]
    )
    rhs = to_device(
        fft.plane_wave_moments(cpu.centres, h, q * INCIDENT, amplitude, 4)[:, :4].ravel(), device
    )
    (y, iterations, residual), seconds = timed(
        device, lambda: torch_gmres(lambda v: product(precondition(v)), rhs, tol=1e-12, maxiter=60)
    )
    psi = precondition(y).cpu().numpy().reshape(n, 4, 9)
    return psi, {
        "iterations": iterations,
        "residual": residual,
        "gmres_s": seconds,
        "difference_from_the_cpu_solver": difference(psi, cpu.psi),
    }


def check(n_sub: int, device: torch.device) -> dict:
    """Both comparisons at every frequency."""
    h = RADIUS / n_sub
    top = KS_H * REF.beta / h
    series = DistantBlockSweep(n_sub, h, REF, top, workers=2)
    sampled = SampledBlockSweep(n_sub, h, REF, top)
    on_device = DeviceSeries(series, device)
    on_device.blocks(top)  # the first call sets the device up
    rows = []
    for fraction in FRACTIONS:
        omega = fraction * top
        quadrature = fft.canonical_blocks(n_sub, h, omega, REF)
        by_numpy, numpy_s = timed(device, lambda omega=omega: series.blocks(omega))
        formed, device_s = timed(device, lambda omega=omega: on_device.blocks(omega))
        blocks = dict(zip(series.offsets, formed.cpu().numpy(), strict=True))
        routes = {
            "quadrature": quadrature,
            "series": {**quadrature, **blocks},
            "sampling": fft.canonical_blocks(n_sub, h, omega, REF, sweep=sampled),
        }
        cpu = fft.solve_graded_sphere_fft(
            omega, RADIUS, REF, CONTRAST, n_sub, profile, INCIDENT, INCIDENT, "P"
        )
        if not rows:
            device_solve(quadrature, cpu, n_sub, device)  # the first solve sets the device up
        rows.append(
            {
                "k_S_h": fraction * KS_H,
                "distant_blocks_on_the_device_s": device_s,
                "distant_blocks_by_numpy_s": numpy_s,
                "largest_difference_from_numpy": max(difference(blocks[o], by_numpy[o]) for o in blocks),
                "largest_difference_from_quadrature": max(
                    difference(blocks[o], quadrature[o]) for o in blocks
                ),
                "solves": {name: device_solve(b, cpu, n_sub, device)[1] for name, b in routes.items()},
            }
        )
        print(rows[-1], flush=True)
    return {"cells_across": n_sub, "rows": rows}


def failures(record: dict) -> list[str]:
    """What is over its tolerance."""
    out = []
    for row in record["rows"]:
        at = f"k_S h = {row['k_S_h']:.3f}"
        for key in ("largest_difference_from_numpy", "largest_difference_from_quadrature"):
            if not row[key] < BLOCK_TOL:
                out.append(f"{at}: blocks, {key} {row[key]:.1e}, over {BLOCK_TOL:.0e}")
        for name, solve in row["solves"].items():
            if not solve["difference_from_the_cpu_solver"] < SOLVE_TOL:
                out.append(
                    f"{at}: {name}, solution differs by {solve['difference_from_the_cpu_solver']:.1e}"
                )
            if not solve["residual"] < RESIDUAL_TOL:
                out.append(f"{at}: {name}, residual {solve['residual']:.1e}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--cells", type=int, default=CELLS, help="cells across the sphere's radius")
    args = parser.parse_args()
    device = torch.device(args.device)
    record = check(args.cells, device)
    wrong = failures(record)
    print("\n".join(wrong) or "all within tolerance")
    if device.type == "cuda":
        gpu = {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_device_GB": torch.cuda.max_memory_allocated() / 1e9,
        }
        write_record(__file__, {"machine": {**machine_record(), **gpu}, "passed": not wrong, **record})
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
