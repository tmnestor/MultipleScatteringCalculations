"""A graded body across a welded interface: the order of convergence of the field outside it.

Medium A (5.0, 3.0 km/s, 2.5 g/cm3) lies over B (6.5, 3.6, 2.8). A smooth ellipsoid with its centre on the interface adds
f(x) (dlambda, dmu, drho) to both, f being 1 in its core, 0 outside it and s^3 (10 - 15 s + 6 s^2) between: the body of
the comparison with SPECFEM3D, smaller. An inclined P wave comes from A. The scattered field is read at five receivers
outside the body, on both sides (``interface_receivers``), on grids of n cells across.

What is expected of cells with a field of degree p and a contrast of degree r (the order rule of the whole-space solver):
order min(2p + 2, 2r + 2), that is 2 for (0, 0) and (1, 0), and 4 for (1, 1). With one value of the contrast in each cell
(r = 0), all that the layered solver took before, a linear field is wasted.

The reference is (1, 1) extrapolated from its two finest grids at order 4, so that its own convergence is
judged by the differences of consecutive grids, which use no reference.

The interface set-up depends on the media and on the half-width h of the cells, not on the frequency.  So h is the same on
every grid and the body, the receivers and the wavelength are scaled instead (the same problem, elastic waves having no
length of their own): the set-up of the finest grid then serves them all.

Run:  PYTHONPATH=.:scripts OMP_NUM_THREADS=8 python -u scripts/measure_interface_graded_body.py
Writes scripts/measure_interface_graded_body.json; with --stored, only the orders again from the stored fields.
Its control, in a uniform medium against the exact field: measure_graded_body_control.py.
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from measure_graded_body_control import order_from_differences
from numpy.typing import NDArray

from cubic_scattering import interface_receivers as rec
from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel.site import BatchProfile

OUT = Path(__file__).with_suffix(".json")
A = ReferenceMedium(5.0, 3.0, 2.5)
B = ReferenceMedium(6.5, 3.6, 2.8)
BODY = MaterialContrast(0.3 * A.lam, 0.3 * A.mu, 0.3 * A.rho)
HALF = 0.3  # km, the half-axes along z, x and y
H = 0.05  # km, the half-width of the cells on every grid; n cells across make the half-axes n H
CORE = 0.25  # of the half-axes
OMEGA = 10.0  # rad/s: k_S = 3.3 /km in A, the body 2 k_S HALF = 2 across
SLOWNESS = (0.3 / A.alpha, 0.1 / A.alpha)
RECEIVERS = np.array([[-0.6, 0, 0], [-0.8, 0.5, 0.2], [-0.2, 0.7, -0.3], [0.6, 0, 0], [0.5, -0.6, 0.4]])
GRIDS = {(0, 0): (4, 6, 8), (1, 0): (4, 6, 8), (1, 1): (4, 6, 8, 12)}


def profile(x: NDArray, half: float) -> NDArray:
    """The body's f at points (z, x, y), for half-axes ``half`` and its centre at (0, -H, -H)."""
    r = np.linalg.norm((x - np.array([0.0, -H, -H])) / half, axis=1)
    s = np.clip((1.0 - r) / (1.0 - CORE), 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)


def grid_of(n: int) -> iso.InterfaceGrid:
    """n x n x n cells, half of them on each side; the body's centre is at x = y = -h."""
    m = np.arange(-n // 2, n // 2)
    return iso.InterfaceGrid(np.stack(np.meshgrid(m, m, m, indexing="ij"), -1).reshape(-1, 3), H, A, B)


def set_up(n: int) -> iso.InterfaceCouplings:
    """The interface set-up of the grid n cells across."""
    return iso.InterfaceCouplings(
        grid_of(n),
        window=isp.Window(0.25),
        radius=8.0,
        depth_radius=4.0,
        split=True,
        matrix_free=True,
        workers=8,
    )


def on_smaller_grid(c: iso.InterfaceCouplings, n: int) -> iso.InterfaceCouplings:
    """The set-up of a larger grid for the grid n cells across: the same cells and media, fewer classes."""
    small = copy.copy(c)
    small.grid = grid_of(n)
    layers = set(small.grid.units[:, 0].tolist())
    # canonical offsets (a, b) in h, up to n - 1 cells
    small.classes = {
        k: v
        for k, v in c.classes.items()
        if k[0] in layers and k[1] in layers and max(k[2:]) <= 2 * (n - 1)
    }
    missing = {k for k in small.classes if k not in c.classes}
    assert not missing and len(small.classes) == len(layers) ** 2 * n * (n + 1) // 2, (
        "the set-up lacks classes"
    )
    return small


def fields(c: iso.InterfaceCouplings, n: int, pairs: list[tuple[int, int]]) -> dict:
    """The scattered displacement at the receivers for each (p, r) on one grid, with the number of products."""
    half = n * H
    scale = half / HALF
    omega = OMEGA / scale
    kx, ky = omega * SLOWNESS[0], omega * SLOWNESS[1]
    body = iso.GradedBody(BatchProfile(lambda x: profile(x, half)), BODY, BODY)
    points = RECEIVERS * scale - np.array([0.0, H, H])
    out = {}
    for p, r in pairs:
        t0 = time.time()
        op = iso.MatrixFreeOperator(c, omega, p=p, r=r)
        res, its = iso.solve_interface_gmres(c, omega, body, kx, ky, "P", p=p, r=r, operator=op, tol=1e-9)
        solve, t0 = time.time() - t0, time.time()
        u = rec.scattered_field(res, points) * np.exp(
            1j * (kx + ky) * H
        )  # the incident phase at the body's centre
        out[p, r] = (u[:, :3], its)
        print(
            f"n = {n}, p = {p}, r = {r}: solve {solve:.0f} s ({its} products), "
            f"receivers {time.time() - t0:.0f} s",
            flush=True,
        )
    return out


def main() -> None:
    """Solve on every grid, print the orders and store the fields."""
    got: dict = {}
    grids = sorted({n for ns in GRIDS.values() for n in ns})
    t0 = time.time()
    largest = set_up(grids[-1])
    print(f"set-up {time.time() - t0:.0f} s, {len(largest.classes)} classes", flush=True)
    for n in grids:
        c = on_smaller_grid(largest, n)
        for pair, (u, its) in fields(c, n, [pair for pair, ns in GRIDS.items() if n in ns]).items():
            got[(*pair, n)] = (u, its)
    store(got)


def store(got: dict) -> None:
    """The errors and orders from the fields {(p, r, n): (displacements, products)}, printed and stored.

    The reference assumes fourth order between the two finest grids, so the order of p = r = 1 between those two is 4 by
    construction and is left out; the orders from the differences between three grids need no reference.
    """
    fine, last = GRIDS[1, 1][-1], GRIDS[1, 1][-2]
    ratio = (fine / last) ** 4
    ref = (ratio * got[1, 1, fine][0] - got[1, 1, last][0]) / (ratio - 1)
    size = np.linalg.norm(ref)
    rows = []
    for (p, r), ns in GRIDS.items():
        errors = [float(np.linalg.norm(got[p, r, n][0] - ref) / size) for n in ns]
        steps = [
            float(np.linalg.norm(got[p, r, a][0] - got[p, r, b][0]) / size)
            for a, b in zip(ns[:-1], ns[1:], strict=True)
        ]
        orders = [
            float(np.log(errors[i] / errors[i + 1]) / np.log(ns[i + 1] / ns[i])) for i in range(len(ns) - 1)
        ]
        if (p, r) == (1, 1):
            orders.pop()
        triples = [ns[i : i + 3] for i in range(len(ns) - 2)]
        own = [order_from_differences([got[p, r, n][0] for n in ns3], ns3) for ns3 in triples]
        rows.append(
            {
                "p": p,
                "r": r,
                "cells_across": ns,
                "error": errors,
                "difference": steps,
                "order": orders,
                "triples": triples,
                "order_from_differences": own,
            }
        )
        print(
            f"p = {p}, r = {r}: n {ns}  error {[f'{e:.2e}' for e in errors]}  order {[f'{o:.2f}' for o in orders]}"
            f"  from differences {[f'{o:.2f}' for o in own]}"
        )
    record = {
        "omega": OMEGA,
        "half_axis_km": HALF,
        "core": CORE,
        "receivers_km": RECEIVERS.tolist(),
        "rows": rows,
        "products": {f"p{p} r{r} n{n}": its for (p, r, n), (_, its) in got.items()},
        "fields": {
            f"p{p} r{r} n{n}": [[[float(v.real), float(v.imag)] for v in row] for row in u]
            for (p, r, n), (u, _) in got.items()
        },
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n")


def stored() -> dict:
    """The fields of the stored record, as ``store`` takes them."""
    record = json.loads(OUT.read_text())
    out = {}
    for key, u in record["fields"].items():
        p, r, n = (int(part[1:]) for part in key.split())
        out[p, r, n] = (np.array(u) @ np.array([1.0, 1.0j]), record["products"][key])
    return out


if __name__ == "__main__":
    # --stored: the orders again from the stored fields, without a solve
    store(stored()) if "--stored" in sys.argv[1:] else main()
