#!/usr/bin/env python3
"""How many Gauss points per axis the touching blocks need at each frequency.

The part of a touching block that depends on the frequency, singular as 1/r, is integrated by the Duffy rule of
the s-form with 8 to 24 points per axis, the static part by a rule at round-off, and their sum is compared with
the block from the stored table of universal moments (degree-one cell, relative error in the Frobenius norm).
``measure_sweep_routes.py`` takes the fewest points that reach round-off in each of its sweeps from here.

Run:  python scripts/check_touching_points.py
Writes check_touching_points.json beside this script (seconds).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from measure_sweep_against_fastest_quadrature import (  # noqa: E402
    REF,
    TOUCHING,
    touching_dynamic,
    touching_static,
)
from timing_record import write_record  # noqa: E402

from cubic_scattering.graded_voxel import blocks  # noqa: E402

H = 10.0 / 14
KS_H = (0.0625, 0.3, 0.5)
POINTS = (8, 10, 12, 14, 18, 24)


def main() -> int:
    rows = []
    for c in TOUCHING:
        static = touching_static(c, H, REF, 10, 4)
        for ks_h in KS_H:
            omega = ks_h * REF.beta / H
            table = blocks.near_block_series(c, H, omega, REF, 10, 4)
            errors = {
                str(p): float(
                    np.linalg.norm(static + touching_dynamic(c, H, omega, REF, 10, 4, p) - table)
                    / np.linalg.norm(table)
                )
                for p in POINTS
            }
            rows.append({"contact": list(c), "k_S_h": ks_h, "errors": errors})
            print(c, ks_h, " ".join(f"{p}: {e:.1e}" for p, e in errors.items()), flush=True)
    write_record(__file__, {"rows": rows})
    return 0


if __name__ == "__main__":
    sys.exit(main())
