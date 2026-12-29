#!/usr/bin/env python3
"""The sweep of ``measure_frequency_sweep_cost.py`` against a quadrature that repeats nothing.

That script charges the quadrature with two avoidable costs at every frequency:

* the STATIC (Kelvin) part of the touching blocks, which does not depend on the frequency:
  ``blocks.near_block`` integrates it again on every call, and it is most of the call. It scales with the cell
  size, so it is needed once for a medium;
* the distant blocks offset by offset (``blocks.coupling_block``), where ``blocks.coupling_blocks_far_lattice``
  gives the same Gauss sums with every kernel value shared by the offsets that use it.

Here the static part is integrated once and only the remainder, singular as 1/r, at each frequency, at POINTS per axis
(the fewest that reach round-off), and the distant blocks go on the lattice. Three ways to form all the
blocks of a sweep of the degree-one cell are then compared:

    quadrature    as above;
    series        the stored costs of the Legendre series, its one-off cost for the grid included;
    mixed         the touching blocks from the table of universal moments, the distant ones on the lattice.

``touching`` holds the touching blocks alone, for the self cell and for all four contacts, at both degrees.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_sweep_against_fastest_quadrature.py
Writes measure_sweep_against_fastest_quadrature.json beside this script.
"""

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.effective_contrasts import ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel import blocks  # noqa: E402
from cubic_scattering.graded_voxel.kernel import kernel_9x9  # noqa: E402

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
RADIUS = 10.0
TOUCHING = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))
SWEEPS = (256, 1024)
POINTS = 10
STATIC_POINTS = 12
REPEATS = 3


def touching_static(c: tuple, h: float, ref: ReferenceMedium, n_source: int, n_test: int) -> NDArray:
    """The static part of a touching block by quadrature: needed once, whatever the number of frequencies."""
    out = np.zeros((n_test, n_source, 9, 9), dtype=complex)
    for (m, idx), coef in blocks.static_term_table(ref.alpha, ref.beta, ref.rho).items():
        term = blocks.static_term_integral(m, idx, c, h, STATIC_POINTS, n_source, n_test)
        out += term[:, :, None, None] * coef[None, None]
    return blocks._to_field_rows(out)


def touching_dynamic(
    c: tuple, h: float, omega: float, ref: ReferenceMedium, n_source: int, n_test: int, points: int = POINTS
) -> NDArray:
    """The rest of the block at one frequency: singular as 1/r, by the same (Duffy) rule of the s-form."""
    out = blocks._sform(
        c,
        h,
        (0, 0, 0),
        lambda x: kernel_9x9(x, omega, ref, static=False).reshape(len(x), 81),
        points,
        n_source,
        n_test,
    )
    return blocks._to_field_rows(out.reshape(n_test, n_source, 9, 9))


def seconds(fn: Callable[[], object], repeats: int = REPEATS) -> float:
    """The mean of ``repeats`` calls, after one that fills the caches."""
    fn()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


def relative(a: NDArray, b: NDArray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def touching_cost(contacts: tuple, n_source: int, n_test: int, h: float, omegas: list[float]) -> dict:
    static, dynamic, table, differ = 0.0, [], [], []
    for c in contacts:
        t0 = time.perf_counter()
        fixed = touching_static(c, h, REF, n_source, n_test)
        static += time.perf_counter() - t0
        for w in omegas:
            series = blocks.near_block_series(c, h, w, REF, n_source, n_test)
            differ.append(relative(fixed + touching_dynamic(c, h, w, REF, n_source, n_test), series))
    for w in omegas:
        dynamic.append(
            seconds(lambda w=w: [touching_dynamic(c, h, w, REF, n_source, n_test) for c in contacts])
        )
        table.append(
            seconds(
                lambda w=w: [blocks.near_block_series(c, h, w, REF, n_source, n_test) for c in contacts]
            )
        )
    return {
        "contacts": len(contacts),
        "n_test": n_test,
        "static_once_s": static,
        "dynamic_per_frequency_s": float(np.mean(dynamic)),
        "table_per_frequency_s": float(np.mean(table)),
        "largest_difference_of_the_routes": max(differ),
    }


def main() -> int:
    stored = json.loads((ROOT / "scripts" / "measure_frequency_sweep_cost.json").read_text())
    sweep, grids = stored["sweep"], []
    omegas = [sweep["ka_max"] * j / sweep["frequencies"] * REF.beta / RADIUS for j in sweep["sampled"]]
    for grid in stored["grids"]:
        n = grid["n_sub"]
        h = RADIUS / n
        near = touching_cost(TOUCHING, 10, 4, h, omegas)
        far = float(
            np.mean([seconds(lambda w=w, n=n, h=h: blocks.coupling_blocks_far_lattice(n, h, w, REF, 10, 4))
                     for w in omegas])
        )  # fmt: skip
        series = grid["routes"]["legendre_series"]
        row = {"n_sub": n, "distant_lattice_per_frequency_s": far, **near, "sweeps": {}}
        for count in SWEEPS:
            quadrature = near["static_once_s"] + count * (near["dynamic_per_frequency_s"] + far)
            by_series = series["one_off_s"] + count * series["per_frequency_mean_s"]
            row["sweeps"][str(count)] = {
                "quadrature_s": quadrature,
                "series_s": by_series,
                "mixed_s": count * (near["table_per_frequency_s"] + far),
                "quadrature_over_series": quadrature / by_series,
                "quadrature_over_mixed": quadrature / (count * (near["table_per_frequency_s"] + far)),
                "as_stored_before": grid["legendre_series_against_quadrature"][f"times_cheaper_{count}"],
            }
        grids.append(row)
        print(f"n_sub = {n}: touching, a frequency: {near['dynamic_per_frequency_s']:.3f} s by quadrature, "
              f"{near['table_per_frequency_s']:.4f} from the table; distant {far:.3f}; "
              + "; ".join(f"{c} frequencies: over series {v['quadrature_over_series']:.2f}, over mixed "
                          f"{v['quadrature_over_mixed']:.2f}, stored before {v['as_stored_before']:.1f}"
                          for c, v in row["sweeps"].items()), flush=True)  # fmt: skip
    touching = []
    for contacts in (TOUCHING[:1], TOUCHING):
        for n_source, n_test in ((10, 4), (35, 10)):
            touching.append(touching_cost(contacts, n_source, n_test, RADIUS / 10, omegas))
            print(f"  {len(contacts)} contacts, {n_test} test functions: {touching[-1]}", flush=True)
    write_record(
        __file__,
        {
            "machine": machine_record(),
            "sweep": sweep,
            "points": POINTS,
            "grids": grids,
            "touching": touching,
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
