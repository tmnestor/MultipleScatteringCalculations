"""What would sharpen the small inversion: more angles, more receivers or higher frequencies?

A linear study, around the two half-spaces without a body, where the derivative of the scattered field needs
no solve: it is the pairing of the incident field with the field that a source at each receiver sends into
the cells. The body, the half-spaces, the noise (3 % of the root mean square of each frequency's data) and
the smoothing are those of ``measure_interface_inversion.py``; the body is any with equal relative changes,
since everything here is linear in it. The box is 2.8 x 2.8 x 2.0 km, of cells of 0.2 km, with the unknowns
at their 13 x 13 x 9 inner nodes: 4563 numbers.

For normal matrix G = J^T J over the noise, smoothing D and weight alpha, the recovered model is R t +
(noise), R = (G + alpha D^T D)^-1 G, t the truth, and the covariance of the noise in it is (G + alpha D^T
D)^-1 G (G + alpha D^T D)^-1. So the expected error of the model has two parts, both exact here: what the
smoothing and the design cannot show, and the noise let through. alpha is that of least error.

THE DESIGNS differ from the first one, ten waves, 32 receivers and 6 and 10 rad/s, in one thing at a time.
More waves are also more data, which average the noise; so for each richer design the first one is given
again with its noise lowered by the square root of the ratio of the numbers of data (``control``). Only what
is gained beyond the control comes from the angles or the frequencies themselves.

Run:  PYTHONPATH=. OMP_NUM_THREADS=8 python -u scripts/measure_inversion_design.py
Writes scripts/measure_inversion_design.json.
"""

import json
import math
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.sparse
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_interface_inversion as inversion

from cubic_scattering import interface_solver as iso
from cubic_scattering.graded_voxel.basis import source_expansions
from cubic_scattering.interface_gradient import _operators
from cubic_scattering.interface_receivers import radiated_field_transposed

OUT = Path(__file__).with_suffix(".json")
GRID = (14, 10, 0.2)  # cells across, cells deep, side in km
OMEGAS = (6.0, 10.0, 16.0, 24.0)
WORKERS = 8
ALPHAS = 10.0 ** np.arange(4.0, -6.01, -0.5)
N_FIELD, N_SOURCE = 4, 10  # degree one in field and contrast

WIDE = np.array([-3.6, -1.2, 1.2, 3.6])
NEAR_RECEIVERS = inversion.RECEIVERS
WIDE_RECEIVERS = np.array([(z, x, y) for z in (-1.8, 1.8) for x in WIDE for y in WIDE])
RECEIVERS = np.concatenate([NEAR_RECEIVERS, WIDE_RECEIVERS])
FIRST_WAVES = inversion.WAVES
MORE_WAVES = [
    (wave, angle, 45.0 * k) for wave in ("P", "SV") for angle in (15.0, 30.0, 45.0) for k in range(8)
] + [("P", 0.0, 0.0), ("SV", 0.0, 0.0)]
WAVES = FIRST_WAVES + MORE_WAVES

DESIGNS = {  # waves, receivers, frequencies
    "first": ("first", "near", (6.0, 10.0)),
    "more angles of incidence": ("more", "near", (6.0, 10.0)),
    "more and wider receivers": ("first", "all", (6.0, 10.0)),
    "both": ("more", "all", (6.0, 10.0)),
    "higher frequency added": ("first", "near", (6.0, 10.0, 16.0)),
    "two higher frequencies added": ("first", "near", (6.0, 10.0, 16.0, 24.0)),
    "only the higher frequencies": ("first", "near", (16.0, 24.0)),
    "angles and higher frequencies": ("more", "near", (6.0, 10.0, 16.0, 24.0)),
    "everything": ("more", "all", (6.0, 10.0, 16.0, 24.0)),
}


def wavenumbers(omega: float) -> list[tuple[float, float, str]]:
    """As ``measure_interface_inversion.waves_at``, for all the waves here."""
    out = []
    for wave, angle, azimuth in WAVES:
        q = omega * math.sin(math.radians(angle)) / (inversion.A.alpha if wave == "P" else inversion.A.beta)
        out.append((q * math.cos(math.radians(azimuth)), q * math.sin(math.radians(azimuth)), wave))
    return out


def incident(grid: iso.InterfaceGrid, omega: float, waves: list[tuple[float, float, str]]) -> NDArray:
    """The field of the half-spaces on 1, xi_z, xi_x, xi_y in the cells, (waves, N, 4, 9)."""
    norm = grid.h**3 * np.array([8.0, 8 / 3, 8 / 3, 8 / 3])[:, None]  # the integral of Q_a^2 over the cell
    each = [iso.reference_moments(grid, omega, kx, ky, w, N_FIELD) / norm for kx, ky, w in waves]
    return np.array(each)


def pairing(sent: NDArray, fields: NDArray, omega: float) -> NDArray:
    """The derivative of one datum of every wave with respect to the cells' coefficients, (waves, N, 4,
    3)."""
    unit = np.zeros((4, 4, 9, 9), dtype=complex)
    unit[np.arange(4), np.arange(4)] = np.eye(9)
    tables = source_expansions(unit, N_FIELD, N_SOURCE, N_FIELD)[:, :, :, 0, 0]  # contrast, source, field
    left = np.einsum("nci,acb,lij->nalbj", sent, tables, _operators(omega), optimize=True)
    n, a, m = left.shape[:3]
    flat = left.reshape(n, a * m, -1) @ np.moveaxis(fields, 0, -1).reshape(n, -1, len(fields))
    return np.moveaxis(flat, -1, 0).reshape(len(fields), n, a, m)


def one_receiver(job: tuple[float, int]) -> tuple[float, int, NDArray, NDArray]:
    """The derivative of a receiver's data with respect to the nodes, (3 components, waves, unknowns),
    and the
    data themselves, (3, waves), both of the scaled grid."""
    omega, k = job
    across, deep, side = GRID
    grid, scale = inversion.grid_of(across, deep), 2 * inversion.H / side
    points = scale * RECEIVERS[k : k + 1] - np.array([0.0, inversion.H, inversion.H])
    fields = incident(grid, omega / scale, wavenumbers(omega / scale))
    to_cells = scipy.sparse.csr_matrix(inversion.nodes_to_cells(across, deep))
    truth = inversion.means_of_the_truth(grid, scale, 1)
    core = np.array(inversion.BODIES["moderate"])
    rows, data = [], []
    for component in range(3):
        weights = np.zeros((1, 9), dtype=complex)
        weights[0, component] = 1.0
        sent = radiated_field_transposed(
            grid, omega / scale, np.arange(len(grid.idx)), N_SOURCE, points, weights, tol=1e-7
        )
        j = pairing(sent, fields, omega / scale) * core
        data.append(np.einsum("wnal,na->w", j, truth))
        w = len(j)
        by_node = [to_cells.T @ j[..., m].reshape(w, -1).T for m in range(3)]  # (nodes, waves) each
        rows.append(np.stack(by_node, axis=1).reshape(-1, w).T)
    return omega, k, np.array(rows), np.array(data)


def main() -> None:
    start = time.perf_counter()
    across, deep, side = GRID
    grid = inversion.grid_of(across, deep)
    to_cells = inversion.nodes_to_cells(across, deep)
    truth = inversion.means_of_the_truth(grid, 2 * inversion.H / side, 1)
    n = 3 * to_cells.shape[1]
    of_waves = {"first": np.arange(len(WAVES)) < len(FIRST_WAVES)}
    of_waves["more"] = ~of_waves["first"]
    of_receivers = {
        "near": np.arange(len(RECEIVERS)) < len(NEAR_RECEIVERS),
        "all": np.ones(len(RECEIVERS), bool),
    }

    # normal matrix, J^T data, sum of squares and count of the data, for each frequency, set of waves
    # and set of
    # receivers; the wide receivers alone, for all = near + wide
    kinds = [(w, r) for w in of_waves for r in ("near", "wide")]
    sums = {(o, *k): [np.zeros((n, n)), np.zeros(n), 0.0, 0] for o in OMEGAS for k in kinds}
    jobs = [(omega, k) for omega in OMEGAS for k in range(len(RECEIVERS))]
    os.environ["OMP_NUM_THREADS"] = "1"  # of each worker; this process keeps its own for the eigenproblems
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (omega, k, rows, data) in enumerate(pool.map(one_receiver, jobs)):
            for w, mask in of_waves.items():
                j, d = rows[:, mask].reshape(-1, n), data[:, mask].ravel()
                total = sums[(omega, w, "near" if of_receivers["near"][k] else "wide")]
                real = np.concatenate([j.real, j.imag])
                total[0] += real.T @ real
                total[1] += real.T @ np.concatenate([d.real, d.imag])
                total[2] += float(np.sum(np.abs(d) ** 2))
                total[3] += 2 * d.size
            if (i + 1) % len(RECEIVERS) == 0:
                print(f"[{time.perf_counter() - start:5.0f} s] {omega:g} rad/s", flush=True)

    smooth = inversion.differences(across, deep)
    rough = np.kron(smooth.T @ smooth, np.eye(3))
    norm = np.tile([1.0, 1 / 3, 1 / 3, 1 / 3], len(grid.idx))
    size = float(np.sum(norm * truth.ravel() ** 2)) * 3
    gram = np.kron(to_cells.T @ (norm[:, None] * to_cells), np.eye(3))  # |T m|^2
    centre = np.argmin(np.abs(np.arange(n // 3) - (n // 3 - 1) / 2))  # an odd number of nodes each way

    def expected(design: tuple) -> tuple[dict, Callable[[float], dict]]:
        """The least expected error of the model and its parts; and the same with the noise divided by a
        number."""
        waves, receivers, omegas = design
        g, b, count = np.zeros((n, n)), np.zeros(n), 0
        for omega in omegas:
            parts = [
                sums[(omega, waves, r)] for r in (("near",) if receivers == "near" else ("near", "wide"))
            ]
            power = sum(p[2] for p in parts) / sum(p[3] for p in parts)  # mean square of a real number
            weight = 1 / (inversion.NOISE**2 * power)
            g += weight * sum(p[0] for p in parts)
            b += weight * sum(p[1] for p in parts)
            count += sum(p[3] for p in parts)
        # V^T G V = diag(w) and V^T D^T D V = 1, so that (G + a D^T D)^-1 = V diag(1 / (w + a)) V^T for
        # every a
        w, v = scipy.linalg.eigh(g, rough)
        vb, spread = v.T @ b, np.einsum("ij,ij->j", v, gram @ v)

        def least(lower: float) -> dict:
            best: dict = {}
            for alpha in ALPHAS:
                by = 1 / (lower**2 * w + alpha)
                m = v @ (lower**2 * vb * by)
                missed = to_cells @ m.reshape(-1, 3) - truth.reshape(-1, 1)
                hidden = float(np.sum(norm[:, None] * missed**2)) / size
                noise = float(np.sum(spread * lower**2 * np.maximum(w, 0) * by**2)) / size
                if not best or hidden + noise < best["error"] ** 2:
                    best = {
                        "alpha": float(alpha),
                        "error": math.sqrt(hidden + noise),
                        "not_shown": math.sqrt(hidden),
                        "noise": math.sqrt(noise),
                        "at_the_centre": [float(x) for x in m.reshape(-1, 3)[centre]],
                        "real_data": count,
                    }
            return best

        return least(1.0), least

    nearest = np.linalg.lstsq(np.sqrt(norm)[:, None] * to_cells, np.sqrt(norm) * truth.ravel(), rcond=None)[
        0
    ]
    floor = math.sqrt(float(np.sum(norm * (to_cells @ nearest - truth.ravel()) ** 2)) * 3 / size)
    record: dict = {"unknowns": n, "least_error_of_the_nodes": floor, "designs": {}}
    first, of_noise = expected(DESIGNS["first"])
    print(f"nodes alone {floor:.4f}")
    for name, design in DESIGNS.items():
        got = first if name == "first" else expected(design)[0]
        lower = math.sqrt(got["real_data"] / first["real_data"])
        control = of_noise(lower)
        record["designs"][name] = got | {"control": control, "noise_divided_by": lower}
        print(
            f"[{time.perf_counter() - start:5.0f} s] {name:32s} error {got['error']:.4f} (not shown "
            f"{got['not_shown']:.4f}, noise {got['noise']:.4f})  control {control['error']:.4f}  centre "
            f"{np.round(got['at_the_centre'], 2).tolist()}",
            flush=True,
        )
    OUT.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
