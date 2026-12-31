"""Our side of the comparison: the body across the interface, solved by the volume-integral solver.

The body, media, wave, receivers and frequencies are those of the case ``body`` in cases.yml. The cells are cubes with a field and a contrast of
degree one (p = r = 1), n across the body and 2 n / 3 deep. SPECFEM3D's z points up and its wave comes from below; the first axis of the solver
points the way the wave goes, so that it is SPECFEM3D's z, and medium A of the solver is the lower one.

The set-up depends on the media and the half-width of the cells, not on the frequency. The half-width is therefore the same on every grid, and
the body, the receivers and the wavelength are scaled instead (the same problem, for elastic waves have no length of their own), so that the
set-up of the finest grid serves all.

Run:  PYTHONPATH=.:scripts:comparison/specfem OMP_NUM_THREADS=8 python -u comparison/specfem/solve_body.py 12 18 24
Adds each solution to comparison/specfem/solve_body.json as it is found; one that is there already is not solved again.
About half an hour for the grids 12 and 18 and an hour for 24, on eight threads.
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from make_case import HERE, load
from numpy.typing import NDArray

from cubic_scattering import MaterialContrast, ReferenceMedium
from cubic_scattering import interface_receivers as rec
from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.graded_voxel.site import BatchProfile

OUT = HERE / "solve_body.json"
CASE = "body"
H = 0.05  # km, the half-width of the cells on every grid, in the scaled problem
TOLERANCE = 1e-7


def medium(m: dict) -> ReferenceMedium:
    """km/s and g/cm3, so that moduli are in GPa."""
    return ReferenceMedium(m["alpha"] / 1e3, m["beta"] / 1e3, m["rho"] / 1e3)


def smooth_body(x: NDArray, body: dict, scale: float) -> NDArray:
    """f at points (z, x, y), km, in the scaled problem: the profile of model_external_values.F90."""
    bx, by, bz = (scale * a / 1e3 for a in body["half_axes"])
    r = np.linalg.norm((x - np.array([0.0, -H, -H])) / np.array([bz, bx, by]), axis=1)
    s = np.clip((1.0 - r) / (1.0 - body["core"]), 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)


def grid_of(config: dict, n: int) -> iso.InterfaceGrid:
    """n x n cells across and 2 n / 3 deep, half of the layers on each side; the body's centre is at x = y = -H."""
    if n % 6:
        raise ValueError(f"solve_body: {n} cells across; the number must be a multiple of 6, such as 18.")
    case = config["cases"][CASE]
    m, k = np.arange(-n // 2, n // 2), np.arange(-n // 3, n // 3)
    idx = np.stack(np.meshgrid(k, m, m, indexing="ij"), -1).reshape(-1, 3)
    below, above = (medium(config["media"][case[side]]) for side in ("lower", "upper"))
    return iso.InterfaceGrid(idx, H, below, above)


def set_up(config: dict, n: int) -> iso.InterfaceCouplings:
    return iso.InterfaceCouplings(
        grid_of(config, n),
        window=isp.Window(0.25),
        radius=8.0,
        depth_radius=4.0,
        split=True,
        matrix_free=True,
        workers=8,
    )


def on_smaller_grid(c: iso.InterfaceCouplings, config: dict, n: int) -> iso.InterfaceCouplings:
    """The set-up of a larger grid for the grid n cells across: the same cells and media, fewer classes."""
    small = copy.copy(c)
    small.grid = grid_of(config, n)
    layers = set(small.grid.units[:, 0].tolist())
    small.classes = {
        k: v
        for k, v in c.classes.items()
        if k[0] in layers and k[1] in layers and max(k[2:]) <= 2 * (n - 1)
    }
    if len(small.classes) != len(layers) ** 2 * n * (n + 1) // 2:
        raise RuntimeError(f"solve_body: the set-up lacks classes of the grid {n} cells across.")
    return small


def scattered(c: iso.InterfaceCouplings, config: dict, n: int, frequency: float) -> tuple[NDArray, int]:
    """The scattered displacement (receivers; x, y, z of SPECFEM3D) for an incident wave of unit displacement whose phase is zero at the
    centre of the body, and the number of products."""
    case = config["cases"][CASE]
    body = case["body"]
    if any(body["centre"]):
        raise ValueError(
            "solve_body: the grid is centred on the origin; cases.body.body.centre must be 0, 0, 0."
        )
    scale = n * H / (body["half_axes"][0] / 1e3)
    if (
        not math.isclose(body["half_axes"][2] * 3, body["half_axes"][0] * 2)
        or body["half_axes"][0] != body["half_axes"][1]
    ):
        raise ValueError(
            "solve_body: the grid fits half-axes in the ratio 3 : 3 : 2; see cases.body.body.half_axes."
        )
    omega = 2.0 * math.pi * frequency / scale
    kx = omega * math.sin(math.radians(case["take_off"])) / c.grid.above.alpha
    contrast = MaterialContrast(body["dlambda"] / 1e9, body["dmu"] / 1e9, body["drho"] / 1e3)
    graded = iso.GradedBody(BatchProfile(lambda x: smooth_body(x, body, scale)), contrast, contrast)
    operator = iso.MatrixFreeOperator(c, omega, p=1, r=1)
    res, products = iso.solve_interface_gmres(
        c, omega, graded, kx, 0.0, "P", p=1, r=1, operator=operator, tol=TOLERANCE
    )
    x, y, z = scale * np.array(config["receivers"][case["receivers"]], dtype=float).T / 1e3
    points = np.stack([z, x - H, y - H], axis=1)
    u = rec.scattered_field(res, points)[:, [1, 2, 0]] * np.exp(1j * kx * H)
    return u, products


def main() -> None:
    config = load()
    asked = sorted({int(a) for a in sys.argv[1:]})
    record = json.loads(OUT.read_text()) if OUT.exists() else {"solutions": []}
    done = {(s["cells_across"], s["frequency_Hz"]) for s in record["solutions"]}
    missing = [n for n in asked if any((n, f) not in done for f in config["frequencies"])]
    if not missing:
        return
    t0 = time.time()
    largest = set_up(config, missing[-1])
    print(f"set-up for {missing[-1]} cells across: {time.time() - t0:.0f} s", flush=True)
    for n in missing:
        c = on_smaller_grid(largest, config, n)
        for frequency in config["frequencies"]:
            if (n, frequency) in done:
                continue
            t0 = time.time()
            u, products = scattered(c, config, n, frequency)
            record["solutions"].append(
                {
                    "cells_across": n,
                    "frequency_Hz": frequency,
                    "products": products,
                    "seconds": round(time.time() - t0, 1),
                    "displacement": [[[float(v.real), float(v.imag)] for v in row] for row in u],
                }
            )
            print(f"n = {n}, {frequency:.2f} Hz: {time.time() - t0:.0f} s, {products} products", flush=True)
            Path(OUT).write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
