#!/usr/bin/env python3
"""The control of ``measure_interface_graded_body.py``: the same graded body in a uniform medium, against its exact solution.

At the interface no exact solution is known, and the order of the linear cells read from the differences between grids is
4.04 on 4, 6 and 8 cells across but 3.61 on 6, 8 and 12. Here the established whole-space solver takes a sphere with the same
core, profile and size against the wavelength, on the same grids and finer ones, and its far field is compared with the exact
one. If the order dips in the same place, the dip belongs to the body on coarse grids and not to the interface.

Run:  PYTHONPATH=.:scripts python scripts/measure_graded_body_control.py
Writes scripts/measure_graded_body_control.json.
"""

import json
from pathlib import Path

import measure_graded_voxel_resolution as base
import numpy as np
from numpy.typing import NDArray

from cubic_scattering import MaterialContrast
from cubic_scattering.graded_voxel.farfield import graded_far_field
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft
from cubic_scattering.graded_voxel.site import BatchProfile

OUT = Path(__file__).with_suffix(".json")
GRIDS = (4, 6, 8, 12, 16, 24)
CORE = 0.25  # of the radius, as at the interface
KA = 1.0  # k_S times the radius, as in the upper medium there
SCALE = 0.3 * base.REF.mu / base.CONTRAST.Dmu  # the shear contrast 0.3 of the medium's


def order_from_differences(fields: list[NDArray], ns: tuple[int, int, int]) -> float:
    """The order q at which |u(n1) - u(n2)| / |u(n2) - u(n3)| is that of an error in n^-q; no reference is needed."""
    ratio = np.linalg.norm(fields[0] - fields[1]) / np.linalg.norm(fields[1] - fields[2])
    q = np.linspace(0.5, 8.0, 75001)
    n1, n2, n3 = (float(n) for n in ns)
    return float(q[np.argmin(np.abs((n1**-q - n2**-q) / (n2**-q - n3**-q) - ratio))])


def main() -> None:
    """Solve on every grid and store the errors and the orders."""
    radius, ref = base.RADIUS, base.REF
    core, omega = CORE * radius, KA * ref.beta / radius
    contrast = MaterialContrast(
        *(SCALE * c for c in (base.CONTRAST.Dlambda, base.CONTRAST.Dmu, base.CONTRAST.Drho))
    )
    far = 1e6 * radius
    points = base.obs_points(far, np.linspace(0.2, 2.9, 7))
    exact = base.exact_field("s5", core, omega, SCALE, points)

    def profile(x: NDArray) -> NDArray:
        return base.SHAPES["s5"](np.clip((radius - np.linalg.norm(x, axis=-1)) / (radius - core), 0.0, 1.0))

    fields, errors = [], []
    for n in GRIDS:
        res = solve_graded_sphere_fft(
            omega,
            radius,
            ref,
            contrast,
            n,
            BatchProfile(profile),
            base.K_HAT,
            base.K_HAT,
            "P",
            gmres_tol=1e-10,
        )
        fields.append(sum(graded_far_field(res, points / far, far, base.K_HAT, base.K_HAT, "P")))
        errors.append(float(np.linalg.norm(fields[-1] - exact) / np.linalg.norm(exact)))
        print(f"n = {n:2d}: error {errors[-1]:.3e}", flush=True)
    pairs = list(zip(GRIDS[:-1], GRIDS[1:], strict=True))
    against_exact = [
        float(np.log(errors[i] / errors[i + 1]) / np.log(b / a)) for i, (a, b) in enumerate(pairs)
    ]
    triples = [GRIDS[i : i + 3] for i in range(len(GRIDS) - 2)]
    from_differences = [order_from_differences(fields[i : i + 3], t) for i, t in enumerate(triples)]
    print("order against the exact field:", [round(o, 2) for o in against_exact])
    print("order from the differences:   ", [round(o, 2) for o in from_differences])
    record = {
        "k_S_radius": KA,
        "core": CORE,
        "cells_across": GRIDS,
        "error": errors,
        "order_against_exact": against_exact,
        "triples": triples,
        "order_from_differences": from_differences,
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
