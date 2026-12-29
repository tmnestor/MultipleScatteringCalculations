"""The sharp sphere with four media in the cells its surface cuts, against the exact solution.

The question (docs/2026-12-24-research-review.md, Section 10.2).  With constant cells that hold the fraction of
their volume inside the body, the arithmetic mean of the two media, the scheme is of first order at a sharp
surface.  In one dimension the laminate average restores second order (``measure_cut_cell_1d.py``).  Does it in
three, where the surface crosses the grid obliquely?  (No rule does; cells that end at the surface do,
``measure_cut_element_sphere.py``.)

The experiment is that of ``measure_two_term_fft.py`` (sharp sphere, p = r = 0, P wave along the first axis, nine
directions), with the same exact solution, and the rules of ``graded_voxel.cut_cell``: arithmetic, laminate (the
normal is the radius through the cell's centre), directional and oblique.  The fraction of each cell inside the sphere is
exact along the last axis and a 64 x 64 midpoint rule across, as there, so the arithmetic rows must repeat that
script's stored errors; the largest relative difference is recorded as ``against_stored``.

Columns.  error: the largest difference from the exact far field over the nine directions, as a fraction of its
peak.  first: the same for the first-order error, which needs no solve and does not depend on the rule.  rest: the
same for the error less its first-order part, direction by direction: this is what the rule can change.  Orders are
between successive grids.

Results go to ``measure_cut_cell_sphere.json``, one entry per frequency and contrast, written after every grid.

Run:  PYTHONPATH=. python -u scripts/measure_cut_cell_sphere.py [--ka=0.5,2] [--scale=1,8] [--across=8,16,32]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF, obs_points  # noqa: E402
from measure_graded_voxel_resolution import exact_field  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS, THETA  # noqa: E402

from cubic_scattering.effective_contrasts import MaterialContrast  # noqa: E402
from cubic_scattering.graded_voxel import fft  # noqa: E402
from cubic_scattering.graded_voxel.cut_cell import RULES, cut_cell_contrasts  # noqa: E402
from cubic_scattering.graded_voxel.farfield import graded_far_field  # noqa: E402
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft  # noqa: E402
from cubic_scattering.graded_voxel.octree import uniform_leaves  # noqa: E402
from cubic_scattering.graded_voxel.solver import GradedVoxelResult, plane_wave_moments  # noqa: E402
from cubic_scattering.sphere_scattering import _plane_wave_strain_voigt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).with_suffix(".json")
K_HAT = np.array([1.0, 0.0, 0.0])
EPS = 1e-3
MID = (np.arange(64) + 0.5) / 32.0 - 1.0


_BLOCKS: dict[tuple, dict] = {}
_canonical_blocks = fft.canonical_blocks


def shared_blocks(n_sub: int, h: float, omega: float, *rest) -> dict:
    """The coupling blocks of constant cells, computed once for each grid and frequency: they depend neither on
    the rule nor on the contrast and take nearly all of a solve's time.  Only the constant test and source are
    kept, which is what a solve at p = r = 0 reads; the others are returned as zeros."""
    key = (n_sub, h, omega)
    if key not in _BLOCKS:
        _BLOCKS[key] = {k: b[:1, :1].copy() for k, b in _canonical_blocks(n_sub, h, omega, *rest).items()}
    n_source, n_field = rest[-2:]
    pad = ((0, n_field - 1), (0, n_source - 1), (0, 0), (0, 0))
    return {k: np.pad(b, pad) for k, b in _BLOCKS[key].items()}


def fraction(c: np.ndarray, h: float) -> float:
    """The fraction of a cell's volume inside the sphere, by the rule of ``measure_two_term_fft.py``."""
    x, y = np.meshgrid(c[0] + h * MID, c[1] + h * MID, indexing="ij")
    half = np.sqrt(np.clip(RADIUS**2 - x**2 - y**2, 0.0, None))
    length = np.clip(np.minimum(c[2] + h, half) - np.maximum(c[2] - h, -half), 0.0, None)
    return float(length.mean() / (2.0 * h))


def stored_errors(ka: float, scale: float) -> dict[int, float]:
    """The errors ``measure_two_term_fft.py`` stored for the arithmetic mean, by cells across."""
    suffix = "" if scale == 1.0 else f"_scale{scale:g}"
    path = HERE / f"measure_two_term_fft_ka{ka:g}_core1_p0_sharp{suffix}.json"
    return {r["n"]: r["error"] for r in json.loads(path.read_text())["rows"]} if path.exists() else {}


def orders(rows: list[dict], key: str) -> list[float]:
    """The order between successive grids of one column."""
    return [
        float(np.log(a[key] / b[key]) / np.log(b["across"] / a["across"]))
        for a, b in zip(rows, rows[1:], strict=False)
    ]


def measure(ka: float, scale: float, grids: list[int], save) -> dict:
    """Every rule on every grid, at one frequency and contrast."""
    omega = ka * REF.beta / RADIUS
    rf = 5e8 * RADIUS
    pts = obs_points(rf, THETA)
    contrast = MaterialContrast(CONTRAST.Dlambda * scale, CONTRAST.Dmu * scale, CONTRAST.Drho * scale)

    def field(s: float) -> np.ndarray:
        return exact_field("s5", RADIUS, omega, s, pts)

    exact, exact_born = field(scale), scale * (field(EPS) - field(-EPS)) / (2 * EPS)
    peak = float(np.abs(exact).max())
    stored = stored_errors(ka, scale)
    entry: dict = {
        "ka_s": ka,
        "contrast_scale": scale,
        "nonlinear_fraction": float(np.abs(exact - exact_born).max() / peak),
        "rules": {rule: {"rows": []} for rule in RULES},
    }
    print(f"\nk_S a = {ka:g}, contrast x {scale:g}, nonlinear fraction {entry['nonlinear_fraction']:.3g}")
    for n in grids:
        centres, hs = uniform_leaves(RADIUS, n)
        h = float(hs[0])
        known = {tuple(np.round(c / h).astype(int)): fraction(c, h) for c in centres}

        def held(p: np.ndarray, h: float = h, known: dict = known) -> float:
            """The fraction held by the cell a point lies in (cell centres are odd multiples of h)."""
            key = 2 * np.floor((np.asarray(p) + RADIUS) / (2.0 * h)).astype(int) + 1 - round(RADIUS / h)
            return known.get(tuple(key), 0.0)

        inside = np.array(list(known.values())) > 0.0
        # the scheme's first-order term: each cell holds the mean of the incident wave, and nothing is solved
        c_in, f_in = centres[inside], np.array(list(known.values()))[inside]
        k_p = omega / REF.alpha
        amp = np.concatenate([K_HAT, _plane_wave_strain_voigt(K_HAT, K_HAT, k_p)])
        psi = plane_wave_moments(c_in, h, k_p * K_HAT, amp, 4)[:, :1] / (2.0 * h) ** 3
        delta = cut_cell_contrasts(f_in, c_in, contrast, REF, omega, "arithmetic")
        incident = GradedVoxelResult(
            c_in,
            np.zeros((len(c_in), 3), dtype=int),
            h,
            omega,
            REF,
            delta,
            np.pad(psi, ((0, 0), (0, 3), (0, 0))),
            0,
            0,
        )
        born = sum(graded_far_field(incident, pts / rf, rf, K_HAT, K_HAT, "P"))
        first = born - exact_born
        for rule in RULES:

            def cells(c: np.ndarray, _h: float, rule: str = rule) -> np.ndarray:
                return cut_cell_contrasts(np.array([held(x) for x in c]), c, contrast, REF, omega, rule)

            timings: dict[str, float] = {}
            res = solve_graded_sphere_fft(
                omega,
                RADIUS,
                REF,
                contrast,
                n,
                held,
                K_HAT,
                K_HAT,
                "P",
                p=0,
                r=0,
                timings=timings,
                cell_delta=cells,
            )
            err = sum(graded_far_field(res, pts / rf, rf, K_HAT, K_HAT, "P")) - exact
            row = {
                "across": n,
                "cells": int(inside.sum()),
                "error": float(np.abs(err).max() / peak),
                "first": float(np.abs(first).max() / peak),
                "rest": float(np.abs(err - first).max() / peak),
                "products": int(timings["products"]),
                "seconds": timings["kernel_s"] + timings["solve_s"],
            }
            if rule == "arithmetic" and n in stored:
                row["against_stored"] = abs(row["error"] / stored[n] - 1.0)
            rows = entry["rules"][rule]["rows"]
            rows.append(row)
            for key in ("error", "rest"):
                entry["rules"][rule][f"{key}_orders"] = orders(rows, key)
            note = f"  against stored {row['against_stored']:.1e}" if "against_stored" in row else ""
            last = entry["rules"][rule]["rest_orders"][-1:] or [float("nan")]
            print(
                f"  {n:3d} {rule:12s} error {row['error']:.3e}  first {row['first']:.3e}  rest {row['rest']:.3e}"
                f"  order of rest {last[0]:5.2f}  products {row['products']:3d}  {row['seconds']:.0f} s{note}",
                flush=True,
            )
        save(entry)
    return entry


def main() -> None:
    """Every frequency and contrast asked for, merged into the stored file."""
    fft.canonical_blocks = shared_blocks
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    grids = [int(v) for v in opts.get("across", "8,16,32").split(",")]

    def save(entry: dict) -> None:
        old = json.loads(OUT.read_text())["cases"] if OUT.exists() else []
        key = (entry["ka_s"], entry["contrast_scale"])
        cases = [c for c in old if (c["ka_s"], c["contrast_scale"]) != key] + [entry]
        cases.sort(key=lambda c: (c["ka_s"], c["contrast_scale"]))
        OUT.write_text(json.dumps({"cases": cases}, indent=2) + "\n")

    for ka in (float(v) for v in opts.get("ka", "0.5,2").split(",")):
        for scale in (float(v) for v in opts.get("scale", "1,8").split(",")):
            measure(ka, scale, grids, save)


if __name__ == "__main__":
    main()
