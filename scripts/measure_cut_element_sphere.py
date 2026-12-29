"""The sharp sphere with constant and linear cells that end at its surface, against the exact solution.

The question.  Cells that end at the surface (``graded_voxel.cut_element``) keep the body's own medium and hold their
field on its side only.  What order has the far field with constant fields in them, and what order with linear ones?

The experiment.  The sharp sphere of ``measure_cut_cell_sphere.py``: P wave along the first axis, nine directions, the
same exact solution.  error: the largest difference from the exact far field over the directions, as a fraction of its peak.
first: the same for the error of first order in the contrast, which needs no solve.  rest: the same for the error
less that, direction by direction.  Orders are between successive grids.

``degree`` is the field's degree in a cell, ``reach`` how many cells apart a pair with a cut cell is integrated over
its exact shape, and ``s`` the sub-cells along a cell's side that do it.  The coupling is built once for all contrasts.

Results go to ``measure_cut_element_sphere.json``, one row for each (degree, ka_s, contrast_scale, across, reach, s,
precision), written as it ends.

Run:  PYTHONPATH=. python -u scripts/measure_cut_element_sphere.py --degree=1 --ka=0.5 --scale=1,8 --across=4,8 --reach=2 --s=4
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF, obs_points  # noqa: E402
from measure_graded_voxel_resolution import exact_field  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS, THETA  # noqa: E402

from cubic_scattering.effective_contrasts import MaterialContrast  # noqa: E402
from cubic_scattering.graded_voxel.cut_element import (  # noqa: E402
    ElementSystem,
    element_far_field,
    sphere_elements,
)

OUT = Path(__file__).with_suffix(".json")
K_HAT = np.array([1.0, 0.0, 0.0])
EPS = 1e-3
KEY = ("degree", "ka_s", "contrast_scale", "reach", "s", "precision", "across")


def save(row: dict) -> None:
    """Merge one row into the stored file, replacing an earlier one with the same key."""
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    rows = [r for r in rows if any(r[k] != row[k] for k in KEY)] + [row]
    rows.sort(key=lambda r: tuple(r[k] for k in KEY))
    OUT.write_text(json.dumps({"rows": rows}, indent=1) + "\n")


def measure(
    degree: int, ka: float, scales: list[float], n: int, reach: int, s: int, dtype: type
) -> list[dict]:
    """One grid at one frequency, every contrast."""
    omega = ka * REF.beta / RADIUS
    rf = 5e8 * RADIUS
    pts = obs_points(rf, THETA)

    def field(x: float) -> np.ndarray:
        return exact_field("s5", RADIUS, omega, x, pts)

    born = (field(EPS) - field(-EPS)) / (2 * EPS)
    t = time.perf_counter()
    elements = sphere_elements(RADIUS, n, s)
    shapes = time.perf_counter() - t
    system = ElementSystem(elements, omega, REF, degree, reach, dtype)
    rows = []
    for scale in scales:
        contrast = MaterialContrast(CONTRAST.Dlambda * scale, CONTRAST.Dmu * scale, CONTRAST.Drho * scale)
        res = system.solve(contrast, K_HAT, K_HAT, "P")
        exact = field(scale)
        peak = float(np.abs(exact).max())
        err = element_far_field(res, pts / rf, rf) - exact
        first = element_far_field(res, pts / rf, rf, res.incident) - scale * born
        rows.append(
            {
                "degree": degree,
                "ka_s": ka,
                "contrast_scale": scale,
                "across": n,
                "reach": reach,
                "s": s,
                "precision": np.dtype(dtype).name,
                "cells": len(elements.centres),
                "cut_cells": len(elements.cut),
                "unknowns": int(res.states.size),
                "smallest_part": float(elements.moments[:, 0].min()),
                "error": float(np.abs(err).max() / peak),
                "first": float(np.abs(first).max() / peak),
                "rest": float(np.abs(err - first).max() / peak),
                "shapes_s": shapes,
                **res.timings,
            }
        )
        save(rows[-1])
    return rows


def main() -> None:
    """Every combination asked for, coarse grids first."""
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    names = ("degree", "ka", "scale", "across", "reach", "s")
    values = {k: [float(v) for v in opts[k].split(",")] for k in names}
    dtype = np.complex64 if opts.get("precision", "double") == "single" else np.complex128
    for degree in values["degree"]:
        for ka in values["ka"]:
            for reach in values["reach"]:
                for s in values["s"]:
                    last: dict[float, dict] = {}
                    for n in values["across"]:
                        for row in measure(
                            int(degree), ka, values["scale"], int(n), int(reach), int(s), dtype
                        ):
                            before = last.get(row["contrast_scale"])
                            order = {
                                k: np.log(before[k] / row[k]) / np.log(row["across"] / before["across"])
                                if before
                                else np.nan
                                for k in ("error", "first", "rest")
                            }
                            times = " ".join(
                                f"{row[k]:.1f}"
                                for k in ("shapes_s", "blocks_s", "near_s", "kernel_s", "solve_s")
                            )
                            print(
                                f"p {int(degree)} ka {ka:g} x{row['contrast_scale']:g} reach {int(reach)} s {int(s)} "
                                f"across {int(n):3d}"
                                + "".join(f"  {k} {row[k]:.3e} ({order[k]:5.2f})" for k in order)
                                + f"  products {row['products']:.0f}  s: {times}  near {row['near_bytes'] / 1e9:.2f} GB",
                                flush=True,
                            )
                            last[row["contrast_scale"]] = row


if __name__ == "__main__":
    main()
