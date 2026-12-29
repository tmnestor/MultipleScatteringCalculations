#!/usr/bin/env python3
"""A sweep of frequencies with the distant blocks from stored integrals, against its two rivals.

The blocks of the cells that do not touch, over a whole grid, by three routes that give the same numbers:

    quadrature   ``blocks.coupling_blocks_far_lattice`` at every frequency: the Gauss rule with every kernel
                 value shared between neighbouring offsets (compiled), the fastest quadrature of the package;
    series       ``distant_sweep.DistantBlockSweep``: the power series in the wavenumber, with the phase between
                 the centres taken out where k_S r is above 2; integrals once, a weighted sum at each frequency;
    samples      no series at all: the quadrature at Chebyshev points of the sweep, once, and interpolation in
                 the frequency. The number of points is the smallest at which the Chebyshev coefficients of
                 exp(i k r), Bessel functions of k_max r / 2, are below 1e-14 at the largest separation.

Two sweeps on each grid, n cells across a sphere of radius a. In the narrow one, up to k_S a = 0.5 (that of
Table 7 of the paper), k_S r hardly passes 2. The wide one runs to k_S h = 0.5, six cells to the S wavelength,
where the stored table of touching blocks ends. Costs at four frequencies across each sweep, and the largest
relative difference of each route from the quadrature.

``solves`` puts the blocks in their place: the graded sphere solved at the same frequencies of the wide sweep
with the blocks by quadrature and by the series, the time of the whole solve, and the difference of the answers.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_distant_sweep.py
Writes measure_distant_sweep.json beside this script. It takes two to three minutes; run nothing else meanwhile.
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray  # noqa: TC002
from scipy.special import jv

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gate_sphere_cell_average_vs_mie import CONTRAST  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS, profile  # noqa: E402
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.effective_contrasts import ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel import blocks  # noqa: E402
from cubic_scattering.graded_voxel.distant_sweep import DistantBlockSweep  # noqa: E402
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft  # noqa: E402

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
INCIDENT = np.array([1.0, 0.0, 0.0])
#: (cells across, source monomials, field functions)
GRIDS = ((6, 10, 4), (10, 10, 4), (14, 10, 4), (6, 35, 10))
SWEEPS = (256, 1024)
FRACTIONS = (1 / 256, 0.25, 0.625, 1.0)
NARROW_KS_A, WIDE_KS_H = 0.5, 0.5
WORKERS = 2
TOL = 1e-14
SOLVE_CELLS = 14


def timed(fn: Callable, *args) -> tuple:
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def mean_time(fn: Callable, *args, repeats: int = 2) -> float:
    return float(np.mean([timed(fn, *args)[1] for _ in range(repeats)]))


def worst(a: dict, b: dict) -> float:
    return max(float(np.linalg.norm(a[o] - b[o]) / np.linalg.norm(b[o])) for o in b)


class Samples:
    """The distant blocks interpolated in the frequency from Chebyshev points of (0, omega_max)."""

    def __init__(self, n: int, h: float, omega_max: float, n_source: int, n_test: int) -> None:
        x = omega_max / REF.beta * h * np.sqrt(3.0) * (2.0 * (n - 1) + 2.0) / 2.0
        count = int(np.ceil(x)) + 1
        while abs(jv(count, x)) > TOL:
            count += 1
        theta = np.pi * (2.0 * np.arange(count) + 1.0) / (2.0 * count)
        self.nodes = 0.5 * omega_max * (1.0 + np.cos(theta))
        self.weights = np.sin(theta) * (-1.0) ** np.arange(count)
        rows = [blocks.coupling_blocks_far_lattice(n, h, w, REF, n_source, n_test) for w in self.nodes]
        self.offsets = list(rows[0])
        self.shape = (len(self.offsets), *rows[0][self.offsets[0]].shape)
        self.values = np.stack([np.stack(list(r.values())).ravel().view(float) for r in rows])

    def blocks(self, omega: float) -> dict:
        c = self.weights / (omega - self.nodes)
        full = ((c / c.sum()) @ self.values).view(complex).reshape(self.shape)
        return dict(zip(self.offsets, full, strict=True))


def sweep(n: int, n_source: int, n_test: int, omega_max: float) -> dict:
    h = RADIUS / n
    series, series_once = timed(
        lambda: DistantBlockSweep(n, h, REF, omega_max, n_source, n_test, tol=TOL, workers=WORKERS)
    )
    samples, samples_once = timed(Samples, n, h, omega_max, n_source, n_test)
    per: dict[str, list[float]] = {"quadrature": [], "series": [], "samples": []}
    differ: dict[str, list[float]] = {"series": [], "samples": []}
    for f in FRACTIONS:
        w = f * omega_max
        want = blocks.coupling_blocks_far_lattice(n, h, w, REF, n_source, n_test)
        per["quadrature"].append(
            mean_time(blocks.coupling_blocks_far_lattice, n, h, w, REF, n_source, n_test)
        )
        for name, route in (("series", series), ("samples", samples)):
            differ[name].append(worst(route.blocks(w), want))
            per[name].append(mean_time(route.blocks, w))
    mean = {k: float(np.mean(v)) for k, v in per.items()}
    once = {"quadrature": 0.0, "series": series_once, "samples": samples_once}
    row = {
        "k_S_h_max": omega_max / REF.beta * h,
        "k_S_r_max": omega_max / REF.beta * h * float(series.reach[-1]),
        "offsets": len(series.offsets),
        "offsets_with_phase_taken_out": len(series.offsets) - series.first_phase,
        "sample_points": len(samples.nodes),
        "once_s": once,
        "per_frequency_s": mean,
        "largest_difference": {k: max(v) for k, v in differ.items()},
        "stored_MB": {"series": series.nbytes / 1e6, "samples": samples.values.nbytes / 1e6},
        "repaid_after_frequencies": {
            k: once[k] / (mean["quadrature"] - mean[k]) for k in ("series", "samples")
        },
        "times_cheaper_than_quadrature": {
            str(c): {k: c * mean["quadrature"] / (once[k] + c * mean[k]) for k in ("series", "samples")}
            for c in SWEEPS
        },
    }
    print(f"  k_S r up to {row['k_S_r_max']:.1f}: once series {series_once:.1f} s, samples {samples_once:.1f} s "
          f"({len(samples.nodes)} points); a frequency: quadrature {mean['quadrature']:.3f}, series "
          f"{mean['series']:.4f}, samples {mean['samples']:.4f}; differences {row['largest_difference']}; "
          f"repaid after {row['repaid_after_frequencies']}; cheaper {row['times_cheaper_than_quadrature']}",
          flush=True)  # fmt: skip
    return row


def solves() -> dict:
    """Whole solves of the graded sphere (degree one) across the wide sweep, by both routes."""
    h = RADIUS / SOLVE_CELLS
    top = WIDE_KS_H * REF.beta / h
    distant = DistantBlockSweep(SOLVE_CELLS, h, REF, top, 10, 4, tol=TOL, workers=WORKERS)
    rows = []
    for f in FRACTIONS:
        row: dict = {"k_S_a": f * top * RADIUS / REF.beta}
        answers: dict[str, NDArray] = {}
        for name, given in (("quadrature", None), ("series", distant)):
            parts: dict[str, float] = {}

            def solve(given=given, parts=parts, f=f):
                return solve_graded_sphere_fft(
                    f * top, RADIUS, REF, CONTRAST, SOLVE_CELLS, profile, INCIDENT, INCIDENT,
                    "P", p=1, r=1, timings=parts, distant=given,
                )  # fmt: skip

            solve()  # the tables and the projection of the contrast are made once in a sweep
            result, seconds = timed(solve)
            answers[name] = np.asarray(result.psi)
            row[name] = {"whole_s": seconds, **parts}
        row["difference_of_the_answers"] = float(
            np.linalg.norm(answers["series"] - answers["quadrature"])
            / np.linalg.norm(answers["quadrature"])
        )
        rows.append(row)
        print(f"  solve {row}", flush=True)
    mean = {k: float(np.mean([r[k]["whole_s"] for r in rows])) for k in ("quadrature", "series")}
    return {
        "cells": SOLVE_CELLS,
        "rows": rows,
        "mean_whole_s": mean,
        "quadrature_over_series": mean["quadrature"] / mean["series"],
    }


def main() -> int:
    grids = []
    for n, n_source, n_test in GRIDS:
        print(f"{n} cells across, {n_test} field functions", flush=True)
        blocks.coupling_blocks_far_lattice(n, RADIUS / n, 1.0, REF, n_source, n_test)  # fill the caches
        grids.append(
            {
                "n_sub": n,
                "n_test": n_test,
                "narrow": sweep(n, n_source, n_test, NARROW_KS_A * REF.beta / RADIUS),
                "wide": sweep(n, n_source, n_test, WIDE_KS_H * REF.beta * n / RADIUS),
            }
        )
    write_record(
        __file__,
        {"machine": machine_record(), "workers": WORKERS, "fractions": FRACTIONS, "grids": grids, "solves": solves()},
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
