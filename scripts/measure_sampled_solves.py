#!/usr/bin/env python3
"""Whole solves over a sweep of frequencies, with the blocks made in three ways.

The graded sphere of the paper, CELLS across, cells of degree one, solved at five frequencies of a sweep up to
k_S h = 0.5 (about six cells to the S wavelength):

    quadrature  ``fft.canonical_blocks`` at each frequency: the touching blocks from the stored table of moments,
                the others by the shared-lattice quadrature;
    series      ``distant_sweep.DistantBlockSweep`` for the cells that do not touch;
    sampling    ``sampled_sweep.SampledBlockSweep`` for every block.

For each: what is paid once, the time of a whole solve and of its parts, and the totals over sweeps of 128, 256 and
1024 frequencies, solves included. The blocks of the two sweeps are compared with those of the first route.
``storage`` is the memory each sweep takes on larger grids, from the shapes the code itself uses; nothing is built.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_sampled_solves.py
Writes measure_sampled_solves.json beside this script. It takes about a minute and a half; run nothing else meanwhile.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gate_sphere_cell_average_vs_mie import CONTRAST, REF  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS, profile  # noqa: E402
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.graded_voxel import distant_sweep, sampled_sweep  # noqa: E402
from cubic_scattering.graded_voxel.distant_sweep import BlockSweep, DistantBlockSweep  # noqa: E402
from cubic_scattering.graded_voxel.fft import canonical_blocks, solve_graded_sphere_fft  # noqa: E402
from cubic_scattering.graded_voxel.sampled_sweep import SampledBlockSweep  # noqa: E402

CELLS = 14
KS_H = 0.5
FRACTIONS = (1 / 256, 0.2, 0.45, 0.7, 1.0)
SWEEPS = (128, 256, 1024)
INCIDENT = np.array([1.0, 0.0, 0.0])


def storage() -> list[dict]:
    rows = []
    for degree, size in ((1, (10, 4)), (2, (35, 10))):
        for n in (14, 24, 40):
            series = distant_sweep.store_shape(n, KS_H, *size)
            samples = sampled_sweep.store_shape(n, KS_H, *size)
            rows.append(
                {
                    "degree": degree,
                    "cells_across": n,
                    "terms": series[1],
                    "samples": samples[0],
                    "series_GB": 8e-9 * math.prod(series),
                    "sampling_GB": 16e-9 * math.prod(samples),
                    "one_frequency_GB": 16e-9 * math.prod(samples[1:]),
                }
            )
            print(f"  storage {rows[-1]}")
    return rows


def main() -> int:
    h = RADIUS / CELLS
    top = KS_H * REF.beta / h
    canonical_blocks(CELLS, h, top, REF)  # fill the caches: the stored moments, the rules
    routes: dict[str, BlockSweep | None] = {"quadrature": None}
    once, stored = {"quadrature": 0.0}, {"quadrature": 0.0}
    for name, make in (
        ("series", lambda: DistantBlockSweep(CELLS, h, REF, top, workers=2)),
        ("sampling", lambda: SampledBlockSweep(CELLS, h, REF, top)),
    ):
        t0 = time.perf_counter()
        made = make()
        once[name], stored[name], routes[name] = time.perf_counter() - t0, made.nbytes / 1e6, made
        print(f"{name}: once {once[name]:.1f} s, {stored[name]:.0f} MB", flush=True)

    def solve(omega: float, sweep: BlockSweep | None) -> dict:
        parts: dict[str, float] = {}
        t0 = time.perf_counter()
        solve_graded_sphere_fft(
            omega,
            RADIUS,
            REF,
            CONTRAST,
            CELLS,
            profile,
            INCIDENT,
            INCIDENT,
            "P",
            timings=parts,
            sweep=sweep,
        )
        return {"whole_s": time.perf_counter() - t0, **parts}

    solve(top, None)  # the tables made once in a sweep
    rows = []
    for f in FRACTIONS:
        want = canonical_blocks(CELLS, h, f * top, REF)
        row: dict = {"k_S_h": f * KS_H, "largest_difference_of_the_blocks": {}}
        for name, sweep in routes.items():
            if sweep is not None:
                got = canonical_blocks(CELLS, h, f * top, REF, sweep=sweep)
                row["largest_difference_of_the_blocks"][name] = max(
                    float(np.linalg.norm(got[o] - want[o]) / np.linalg.norm(want[o])) for o in want
                )
            row[name] = min((solve(f * top, sweep) for _ in range(2)), key=lambda r: r["whole_s"])
        rows.append(row)
        print(f"k_S h {f * KS_H:.3f}: " + ", ".join(f"{k} {row[k]['whole_s']:.2f} s" for k in routes)
              + f"; blocks differ by {row['largest_difference_of_the_blocks']}", flush=True)  # fmt: skip
    mean = {k: float(np.mean([r[k]["whole_s"] for r in rows])) for k in routes}
    totals = {str(n): {k: once[k] + n * mean[k] for k in routes} for n in SWEEPS}
    print(f"mean {mean}\ntotals {totals}")
    write_record(
        __file__,
        {
            "machine": machine_record(),
            "cells_across": CELLS,
            "once_s": once,
            "stored_MB": stored,
            "rows": rows,
            "mean_whole_s": mean,
            "totals_s": totals,
            "storage": storage(),
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
