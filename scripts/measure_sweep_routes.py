#!/usr/bin/env python3
"""Every coupling block of a grid over a sweep of frequencies: the cost of four routes to the same numbers.

    quadrature   nothing repeated that need not be: the static part of the touching blocks once, the rest of them
                 at each frequency (``measure_sweep_against_fastest_quadrature``), and the cells that do not touch
                 by ``blocks.coupling_blocks_far_lattice``, the Gauss rule with every kernel value shared between
                 neighbouring offsets (compiled);
    mixed        the touching blocks from the stored table of universal moments, the others as above;
    series       the touching blocks from the table, the others by ``distant_sweep.DistantBlockSweep``: the power
                 series in the wavenumber with the phase between the cells' centres taken out.
                 Integrals once for the grid, a weighted sum at each frequency;
    sampling     neither table nor series: the quadrature of the first route at Chebyshev points of the sweep,
                 once, and interpolation of every block in the frequency. The number of points is the smallest at
                 which the Chebyshev coefficients of exp(i k r), Bessel functions of k_max r / 2, are below 1e-14
                 at the largest separation.

Two sweeps on each grid, n cells across a sphere of radius a. The narrow one runs up to k_S a = 0.5, the
wide one to k_S h = 0.5, six cells to the S wavelength,
where the stored table of touching blocks ends. The cost of a frequency is the mean of four across each sweep, each the fastest of
three runs with the routes taken in turn, and what is paid once is the faster of two. Also the largest
relative difference of each route from the quadrature over all the blocks.

Whole solves with these blocks are timed by ``measure_sampled_solves.py``.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_sweep_routes.py
Writes measure_sweep_routes.json beside this script. It takes about seven minutes; run nothing else meanwhile.
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.special import jv

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from measure_sweep_against_fastest_quadrature import (  # noqa: E402
    TOUCHING,
    touching_dynamic,
    touching_static,
)
from pilot_graded_sphere_vs_exact import RADIUS  # noqa: E402
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.effective_contrasts import ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel import blocks  # noqa: E402
from cubic_scattering.graded_voxel.distant_sweep import DistantBlockSweep  # noqa: E402

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
INCIDENT = np.array([1.0, 0.0, 0.0])
#: (cells across, source monomials, field functions)
GRIDS = ((6, 10, 4), (10, 10, 4), (14, 10, 4), (6, 35, 10))
SWEEPS = (256, 1024)
FRACTIONS = (1 / 256, 0.25, 0.625, 1.0)
NARROW_KS_A, WIDE_KS_H = 0.5, 0.5
#: Gauss points per axis for the touching blocks: the fewest that agree with the table of moments to round-off
#: (10 leave 3e-13 at k_S h = 0.5)
NARROW_POINTS, WIDE_POINTS = 10, 12
WORKERS = 2
REPEATS = 3
TOL = 1e-14
SOLVE_CELLS = 14


def timed(fn: Callable, *args) -> tuple:
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def best_time(fn: Callable, *args, repeats: int = 2) -> tuple:
    """The last result and the fastest of the runs: whatever else the machine does only ever adds time."""
    seconds = []
    for _ in range(repeats):
        out = None  # let go of the last one first: the samples are large
        out, s = timed(fn, *args)
        seconds.append(s)
    return out, min(seconds)


def worst(a: dict, b: dict) -> float:
    return max(float(np.linalg.norm(a[o] - b[o]) / np.linalg.norm(b[o])) for o in b)


def near_static(h: float, n_source: int, n_test: int) -> dict:
    return {c: touching_static(c, h, REF, n_source, n_test) for c in TOUCHING}


def near_quadrature(static: dict, h: float, omega: float, n_source: int, n_test: int, points: int) -> dict:
    return {c: s + touching_dynamic(c, h, omega, REF, n_source, n_test, points) for c, s in static.items()}


def near_table(h: float, omega: float, n_source: int, n_test: int) -> dict:
    return {c: blocks.near_block_series(c, h, omega, REF, n_source, n_test) for c in TOUCHING}


class Samples:
    """Every block interpolated in the frequency from Chebyshev points of (0, omega_max)."""

    def __init__(self, blocks_at: Callable[[float], dict], omega_max: float, reach: float) -> None:
        x = omega_max / REF.beta * reach / 2.0
        count = int(np.ceil(x)) + 1
        while abs(jv(count, x)) > TOL:
            count += 1
        theta = np.pi * (2.0 * np.arange(count) + 1.0) / (2.0 * count)
        self.nodes = 0.5 * omega_max * (1.0 + np.cos(theta))
        self.weights = np.sin(theta) * (-1.0) ** np.arange(count)
        rows = [blocks_at(w) for w in self.nodes]
        self.offsets = list(rows[0])
        self.shape = (len(self.offsets), *rows[0][self.offsets[0]].shape)
        self.values = np.stack([np.stack(list(r.values())).ravel().view(float) for r in rows])

    def blocks(self, omega: float) -> dict:
        c = self.weights / (omega - self.nodes)
        full = ((c / c.sum()) @ self.values).view(complex).reshape(self.shape)
        return dict(zip(self.offsets, full, strict=True))


def sweep(n: int, n_source: int, n_test: int, omega_max: float, points: int) -> dict:
    h, size = RADIUS / n, (n_source, n_test)
    static, static_once = best_time(near_static, h, *size)

    def quadrature(w: float) -> dict:
        far = blocks.coupling_blocks_far_lattice(n, h, w, REF, *size)
        return near_quadrature(static, h, w, *size, points) | far

    distant, distant_once = best_time(
        lambda: DistantBlockSweep(n, h, REF, omega_max, *size, tol=TOL, workers=WORKERS)
    )
    reach = h * 2.0 * np.sqrt(3.0) * n  # from corner to corner of the grid's cube
    samples, samples_once = best_time(Samples, quadrature, omega_max, reach)
    routes: dict[str, Callable[[float], dict]] = {
        "quadrature": quadrature,
        "mixed": lambda w: (
            near_table(h, w, *size) | blocks.coupling_blocks_far_lattice(n, h, w, REF, *size)
        ),
        "series": lambda w: near_table(h, w, *size) | distant.blocks(w),
        "sampling": samples.blocks,
    }
    per: dict[str, list[float]] = {k: [] for k in routes}
    differ: dict[str, float] = dict.fromkeys(routes, 0.0)
    for f in FRACTIONS:
        w = f * omega_max
        want = quadrature(w)
        for name, route in routes.items():
            differ[name] = max(differ[name], worst(route(w), want))
        runs = [{name: timed(route, w)[1] for name, route in routes.items()} for _ in range(REPEATS)]
        for name in routes:
            per[name].append(min(r[name] for r in runs))
    once = {
        "quadrature": static_once,
        "mixed": 0.0,
        "series": distant_once,
        "sampling": static_once + samples_once,
    }
    mean = {k: float(np.mean(v)) for k, v in per.items()}
    row = {
        "k_S_h_max": omega_max / REF.beta * h,
        "k_S_r_max": omega_max / REF.beta * reach,
        "offsets": len(distant.offsets),
        "sample_points": len(samples.nodes),
        "touching_points": points,
        "once_s": once,
        "per_frequency_s": mean,
        "totals_s": {str(c): {k: once[k] + c * mean[k] for k in routes} for c in SWEEPS},
        "largest_difference": differ,
        "stored_MB": {"series": distant.nbytes / 1e6, "sampling": samples.values.nbytes / 1e6},
    }
    print(f"  k_S r up to {row['k_S_r_max']:.1f}, {len(samples.nodes)} sample points")
    for k in routes:
        print(f"    {k:10s} once {once[k]:6.1f} s, a frequency {1e3 * mean[k]:6.1f} ms, "
              + ", ".join(f"{c}: {row['totals_s'][str(c)][k]:6.1f} s" for c in SWEEPS)
              + f", differs by {differ[k]:.1e}", flush=True)  # fmt: skip
    return row


def main() -> int:
    grids = []
    for n, n_source, n_test in GRIDS:
        print(f"{n} cells across, {n_test} field functions", flush=True)
        blocks.coupling_blocks_far_lattice(n, RADIUS / n, 1.0, REF, n_source, n_test)  # fill the caches
        near_table(RADIUS / n, WIDE_KS_H * REF.beta * n / RADIUS, n_source, n_test)  # read the stored table
        grids.append(
            {
                "n_sub": n,
                "n_test": n_test,
                "narrow": sweep(n, n_source, n_test, NARROW_KS_A * REF.beta / RADIUS, NARROW_POINTS),
                "wide": sweep(n, n_source, n_test, WIDE_KS_H * REF.beta * n / RADIUS, WIDE_POINTS),
            }
        )
    write_record(
        __file__,
        {"machine": machine_record(), "workers": WORKERS, "fractions": FRACTIONS, "grids": grids},
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
