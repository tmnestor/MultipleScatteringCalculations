"""The derivative of the scattered field with respect to a body across a welded interface: is it right, what does it cost, and what would
single scattering give?

The body is the smooth ellipsoid of the Interface paper's comparison with an independent code (its Section ``sec:independent``): half-axes 1.2,
1.2 and 0.8 km, 8 GPa in lambda and mu and 0.3 g/cm3 in rho at its core, a P wave at 20 degrees, 3.18 Hz, eight receivers around it. Here it is
held on 12 x 12 x 8 cells with a field and a contrast of degree one: 1152 cells and 13824 parameters. As in that comparison the cells keep the
half-width 0.05 km and the body, the receivers and the wavelength are scaled by one half; elastic waves have no length of their own.

1. *Right?* Along one direction, every parameter changed at random by up to a tenth of its largest value, the derivative from one adjoint solve
   (``vjp``), the one from one further forward solve (``jvp``), and central differences of the data at two steps, whose error must fall fourfold.
2. *Cost.* Seconds and products with the coupling, of the solve itself and of the gradient with respect to all parameters.
3. *Single scattering.* The misfit of the body at half its contrast against data from the whole body: its gradient, and the one that takes the
   incident field for the field in the body and the field sent back from the receivers for the adjoint field (Born).

Run:  PYTHONPATH=. OMP_NUM_THREADS=8 python -u scripts/measure_interface_gradient.py
Writes scripts/measure_interface_gradient.json.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel.site import BatchProfile, _projection_all
from cubic_scattering.interface_gradient import LinearisedScattering
from cubic_scattering.interface_solver import reference_moments

OUT = Path(__file__).with_suffix(".json")
A, B, H = ReferenceMedium(5.0, 3.0, 2.5), ReferenceMedium(6.5, 3.6, 2.8), 0.05
ACROSS, SCALE = 12, 0.5  # cells across the body; 12 x 0.1 km over 2.4 km
OMEGA = 20.0 / SCALE
CORE = np.array([8.0, 8.0, 0.3])  # GPa, GPa, g/cm3
RECEIVERS = np.array(  # x, y, z in km, z down, as in the paper
    [
        [0, 0, -1.5],
        [0, 0, 1.5],
        [0.9, 0.6, -1.2],
        [-0.9, 0.6, 1.2],
        [1.7, 0, -0.6],
        [1.7, 0, 0.6],
        [-0.6, -1.6, -0.8],
        [-1.1, 1.2, 1.3],
    ]
)
STEPS = (0.4, 0.2)
TOLERANCE = 1e-10


def body(x: NDArray) -> NDArray:
    """f at (z, x, y): 1 in the core, 0 at the surface, two continuous derivatives."""
    r = np.linalg.norm((x - np.array([0.0, -H, -H])) / (SCALE * np.array([0.8, 1.2, 1.2])), axis=1)
    s = np.clip(2.0 * (1.0 - r), 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)


def relative(a: NDArray, b: NDArray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main() -> None:
    n = ACROSS
    lateral, depth = np.arange(-n // 2, n // 2), np.arange(-n // 3, n // 3)
    grid = iso.InterfaceGrid(
        np.stack(np.meshgrid(depth, lateral, lateral, indexing="ij"), -1).reshape(-1, 3), H, A, B
    )
    points = SCALE * RECEIVERS[:, [2, 0, 1]] - np.array([0.0, H, H])
    wave = (OMEGA * math.sin(math.radians(20.0)) / A.alpha, 0.0, "P")
    record: dict = {
        "cells": len(grid.idx),
        "parameters": 12 * len(grid.idx),
        "omega_scaled": OMEGA,
        "times_s": {},
    }

    def timed(name, make):
        t0 = time.perf_counter()
        out = make()
        record["times_s"][name] = round(time.perf_counter() - t0, 1)
        print(f"{name}: {record['times_s'][name]} s", flush=True)
        OUT.write_text(json.dumps(record, indent=1) + "\n")
        return out

    couplings = timed(
        "set-up, once for all frequencies",
        lambda: iso.InterfaceCouplings(
            grid,
            window=isp.Window(0.25),
            radius=8.0,
            depth_radius=4.0,
            split=True,
            matrix_free=True,
            workers=8,
        ),
    )
    op = timed("operator at this frequency", lambda: iso.MatrixFreeOperator(couplings, OMEGA, p=1, r=1))
    timed("exchanged products, once a frequency", op._exchanged_products)

    def solve(model):
        return LinearisedScattering(op, model, *wave, points, tol=TOLERANCE)

    profile = _projection_all(BatchProfile(body), grid.centres, H, MaterialContrast(*CORE), A, 1)
    model = profile[:, :4, None] * CORE
    rng = np.random.default_rng(1)
    change = rng.uniform(-1, 1, size=model.shape) * 0.1 * np.abs(model).max(axis=(0, 1))

    # 1 and 2
    whole = timed("one solve and its data", lambda: solve(model))
    record["products_solve"] = whole.products
    weights = rng.normal(size=whole.data.shape) + 1j * rng.normal(size=whole.data.shape)
    gradient = timed("one gradient", lambda: whole.vjp(weights))
    record["products_gradient"] = whole.products - record["products_solve"]
    forward = whole.jvp(change)
    one, two = (weights * forward).sum(), (gradient * change).sum()
    record["adjoint_against_forward"] = float(abs(one - two) / abs(one))
    record["difference_steps"] = list(STEPS)
    record["differences_against_forward"] = [
        relative((solve(model + s * change).data - solve(model - s * change).data) / (2 * s), forward)
        for s in STEPS
    ]
    print({k: v for k, v in record.items() if "against" in k or "products" in k}, flush=True)

    # 3
    half = solve(0.5 * model)
    residual = half.data - whole.data
    true = half.vjp(residual.conj()).real
    sent = half._sent_back(residual.conj())
    incident = reference_moments(grid, OMEGA, *wave, op.n_field)[:, : op.na] / np.diag(op.m9)[None, :, None]
    born = half.pair(sent, incident).real
    size = np.abs(model).max(
        axis=(0, 1)
    )  # weigh each parameter by its size in the body, so that the three compare
    t, b = true * size, born * size
    record["born_gradient_relative_error"] = relative(b, t)
    record["born_gradient_cosine"] = float((t * b).sum() / np.linalg.norm(t) / np.linalg.norm(b))
    record["born_by_parameter"] = {
        name: relative(b[..., i], t[..., i]) for i, name in enumerate(("lambda", "mu", "rho"))
    }
    record["misfit_relative_to_data"] = float((np.linalg.norm(residual) / np.linalg.norm(whole.data)) ** 2)
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
