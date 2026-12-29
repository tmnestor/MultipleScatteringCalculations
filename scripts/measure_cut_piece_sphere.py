"""The sharp sphere with constant cells that end at its surface, against the exact solution.

The question.  With constant cells the averaged media of ``measure_cut_cell_sphere.py`` leave an error of first order
at a sharp surface.  Here a cut cell keeps the body's own medium and its constant state applies to the part of the
cell inside the body (``graded_voxel.cut_piece``).  Is the scheme then of second order, and at what cost?

The experiment is that of ``measure_cut_cell_sphere.py``: P wave along the first axis, nine directions, the same exact
solution, and the same columns.  error: the largest difference from the exact far field over the directions, as a
fraction of its peak.  first: the same for the error of first order in the contrast, each part holding the mean of
the incident wave over itself, which needs no solve.  rest: the same for the error less that, direction by direction.
Orders are between successive grids.

Two numbers belong to the method: ``reach``, how many cells apart a pair with a cut cell is still integrated over its
exact shape, and ``s``, the sub-cells along a cell's side that do it.  Every row records them, the time of each stage,
the memory of the corrections and of the kernel, and the number of products.

Results go to ``measure_cut_piece_sphere.json``, one row for each (ka_s, scale, across, reach, s), written as it ends.

Run:  PYTHONPATH=. python -u scripts/measure_cut_piece_sphere.py --ka=0.5 --scale=1,8 --across=4,8,16 --reach=1 --s=4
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
from cubic_scattering.graded_voxel.cut_piece import (  # noqa: E402
    incident_states,
    piece_far_field,
    solve_pieces,
    sphere_pieces,
)

OUT = Path(__file__).with_suffix(".json")
K_HAT = np.array([1.0, 0.0, 0.0])
EPS = 1e-3
KEY = ("ka_s", "contrast_scale", "across", "reach", "s")


def save(row: dict) -> None:
    """Merge one row into the stored file, replacing an earlier one with the same key."""
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    rows = [r for r in rows if any(r[k] != row[k] for k in KEY)] + [row]
    rows.sort(key=lambda r: (r["ka_s"], r["contrast_scale"], r["reach"], r["s"], r["across"]))
    OUT.write_text(json.dumps({"rows": rows}, indent=1) + "\n")


def measure(ka: float, scale: float, n: int, reach: int, s: int, dtype: type) -> dict:
    """One grid at one frequency and contrast."""
    omega = ka * REF.beta / RADIUS
    rf = 5e8 * RADIUS
    pts = obs_points(rf, THETA)
    contrast = MaterialContrast(CONTRAST.Dlambda * scale, CONTRAST.Dmu * scale, CONTRAST.Drho * scale)

    def field(x: float) -> np.ndarray:
        return exact_field("s5", RADIUS, omega, x, pts)

    exact, exact_born = field(scale), scale * (field(EPS) - field(-EPS)) / (2 * EPS)
    peak = float(np.abs(exact).max())
    t = time.perf_counter()
    pieces = sphere_pieces(RADIUS, n, s)
    shapes = time.perf_counter() - t
    res = solve_pieces(pieces, omega, REF, contrast, K_HAT, K_HAT, "P", reach, dtype=dtype)
    err = piece_far_field(res, pts / rf, rf) - exact
    mean = incident_states(pieces, omega, REF, K_HAT, K_HAT, "P") / pieces.volumes[:, None]
    first = piece_far_field(res, pts / rf, rf, mean) - exact_born
    return {
        "ka_s": ka,
        "contrast_scale": scale,
        "across": n,
        "reach": reach,
        "s": s,
        "precision": np.dtype(dtype).name,
        "cells": len(pieces.volumes),
        "cut_cells": len(pieces.cut),
        "smallest_part": float(pieces.linear[:, 0].min()),
        "error": float(np.abs(err).max() / peak),
        "first": float(np.abs(first).max() / peak),
        "rest": float(np.abs(err - first).max() / peak),
        "shapes_s": shapes,
        **res.timings,
    }


def main() -> None:
    """Every combination asked for, coarse grids first."""
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    values = {k: [float(v) for v in opts[k].split(",")] for k in ("ka", "scale", "across", "reach", "s")}
    dtype = np.complex64 if opts.get("precision", "double") == "single" else np.complex128
    for ka in values["ka"]:
        for scale in values["scale"]:
            for reach in values["reach"]:
                for s in values["s"]:
                    last: dict | None = None
                    for n in values["across"]:
                        row = measure(ka, scale, int(n), int(reach), int(s), dtype)
                        save(row)
                        order = {
                            k: np.log(last[k] / row[k]) / np.log(row["across"] / last["across"])
                            if last
                            else np.nan
                            for k in ("error", "first", "rest")
                        }
                        times = " ".join(
                            f"{row[k]:.1f}"
                            for k in ("shapes_s", "blocks_s", "near_s", "kernel_s", "solve_s")
                        )
                        print(
                            f"ka {ka:g} x{scale:g} reach {int(reach)} s {int(s)} across {int(n):3d}"
                            + "".join(f"  {k} {row[k]:.3e} ({order[k]:5.2f})" for k in order)
                            + f"  products {row['products']:.0f}  s: {times}  near {row['near_bytes'] / 1e9:.2f} GB",
                            flush=True,
                        )
                        last = row


if __name__ == "__main__":
    main()
