#!/usr/bin/env python3
"""The sweep of ``measure_frequency_sweep_cost.py`` against the package's fastest quadrature.

That script times the quadrature of the distant blocks offset by offset (``blocks.coupling_block``). The
package also has ``blocks.coupling_blocks_far_lattice``, the same Gauss rule with the kernel evaluated once on
a lattice that neighbouring offsets share, equal to round-off and much cheaper. This script times it on the
same grids and frequencies, and compares three ways to form all the blocks of a sweep:

    quadrature    the touching blocks by ``near_block``, the distant ones on the lattice, at each frequency;
    series        the stored costs of the Legendre series, its one-off cost for the grid included;
    mixed         the touching blocks from the table of universal moments, the distant ones on the lattice.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_sweep_against_fastest_quadrature.py
Writes measure_sweep_against_fastest_quadrature.json beside this script.
"""

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.effective_contrasts import ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel import blocks  # noqa: E402

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
RADIUS = 10.0
TOUCHING = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))
SWEEPS = (256, 1024)


def seconds(fn: Callable[[float], None], omega: float) -> float:
    t0 = time.perf_counter()
    fn(omega)
    return time.perf_counter() - t0


def main() -> int:
    stored = json.loads((ROOT / "scripts" / "measure_frequency_sweep_cost.json").read_text())
    sweep, grids = stored["sweep"], []
    for grid in stored["grids"]:
        n = grid["n_sub"]
        h = RADIUS / n
        omegas = [sweep["ka_max"] * j / sweep["frequencies"] * REF.beta / RADIUS for j in sweep["sampled"]]

        def far(omega: float, n: int = n, h: float = h) -> None:
            blocks.coupling_blocks_far_lattice(n, h, omega, REF, 10, 4)

        def near(omega: float, h: float = h) -> None:
            for c in TOUCHING:
                blocks.near_block(c, h, omega, REF)

        def table(omega: float, h: float = h) -> None:
            for c in TOUCHING:
                blocks.near_block_series(c, h, omega, REF)

        far(omegas[-1])  # the first call builds the rules, and the table is read and contracted once
        first_use = seconds(table, omegas[-1])
        mean = {name: float(np.mean([seconds(fn, w) for w in omegas]))
                for name, fn in (("distant_lattice", far), ("touching_quadrature", near), ("touching_table", table))}  # fmt: skip
        series = grid["routes"]["legendre_series"]
        row = {
            "n_sub": n,
            "first_use_of_the_table_s": first_use,
            "per_frequency_mean_s": mean,
            "sweeps": {},
        }
        for count in SWEEPS:
            quadrature = count * (mean["touching_quadrature"] + mean["distant_lattice"])
            row["sweeps"][str(count)] = {
                "quadrature_over_series": quadrature
                / (series["one_off_s"] + count * series["per_frequency_mean_s"]),
                "quadrature_over_mixed": quadrature
                / (first_use + count * (mean["touching_table"] + mean["distant_lattice"])),
                "as_stored_before": grid["legendre_series_against_quadrature"][f"times_cheaper_{count}"],
            }
        grids.append(row)
        print(
            f"n_sub = {n}: "
            + "; ".join(
                f"{c} frequencies: "
                + ", ".join(f"{k.replace('_', ' ')} {v:.1f}" for k, v in row["sweeps"][str(c)].items())
                for c in SWEEPS
            ),
            flush=True,
        )
    write_record(__file__, {"machine": machine_record(), "sweep": sweep, "grids": grids})
    return 0


if __name__ == "__main__":
    sys.exit(main())
