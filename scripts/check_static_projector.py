#!/usr/bin/env python3
"""The bound on the inverse of the elastic scheme, on the package's coupling blocks in three dimensions.

In the static limit the strain radiated by a stress source is e = -Gamma m. With C0 the background's stiffness, Gamma C0 is the
orthogonal projector, in the energy product int e : C0 : e', onto the strains that are gradients of a displacement. Held on
the cells' polynomials, by the projection P, it becomes Q = P Gamma C0 P, self-adjoint with its spectrum in [0, 1]. Write the
contrast in a cell as C0 s, so that 1 + s is the ratio of the total stiffness to the background's. The static scheme inverts 1 + Q s,

    (1 + Q s)^-1 = 1 - Q^1/2 (1 + Q^1/2 s Q^1/2)^-1 Q^1/2 s,

and if 1 + s >= c, 0 < c <= 1, then 1 + Q^1/2 s Q^1/2 >= c, and in the energy norm

    |(1 + Q s)^-1| <= 1 + max |s| / c,                                                                  (bound)

at any cell size, any degree and any sign of the contrast.

Checked here on a cube of cells with the package's blocks: that Q is self-adjoint with its spectrum in [0, 1]; and the
bound, for contrasts constant in each cell, drawn at random between the softest and the stiffest or taking those two alone.

Run:  python scripts/check_static_projector.py        (some seconds)
Writes check_static_projector.json beside this script.
"""

import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cubic_scattering import MaterialContrast, ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel.basis import gram_test  # noqa: E402
from cubic_scattering.graded_voxel.cut_element import contrast_matrix  # noqa: E402
from cubic_scattering.graded_voxel.fft import offset_blocks  # noqa: E402

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
KS_H = 1e-5  # so low that the strain radiated by a stress is the static one
CASES = ((2, 0), (3, 0), (4, 0), (2, 1), (3, 1), (4, 1))
#: (softest, stiffest) ratio of the total stiffness to the background's
RATIOS = ((0.5, 1.0), (0.1, 1.0), (1.0, 8.0), (0.1, 8.0), (0.02, 50.0))


def projector(n: int, degree: int) -> NDArray:
    """Q in an orthonormal basis of the cells' functions and of the energy product, for a cube n cells across."""
    functions = 1 if degree == 0 else 4
    blocks = offset_blocks(n, 1.0, KS_H * REF.beta, REF)
    mu = REF.rho * REF.beta**2
    background = MaterialContrast(Dlambda=REF.rho * REF.alpha**2 - 2.0 * mu, Dmu=mu, Drho=0.0)
    stiffness = contrast_matrix(background, 1.0)[
        3:, 3:
    ].real  # in the package's convention, 2 mu on the shears
    energy = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]) @ stiffness  # the symmetric form, m : e
    values, vectors = np.linalg.eigh(energy)
    root = vectors @ np.diag(np.sqrt(values)) @ vectors.T
    norm = 1.0 / np.sqrt(np.diag(gram_test(1.0))[:functions])
    cells = list(np.ndindex(n, n, n))
    size = 6 * functions
    q = np.zeros((len(cells) * size, len(cells) * size))
    for i, a in enumerate(cells):
        for j, b in enumerate(cells):
            k = blocks[a[0] - b[0], a[1] - b[1], a[2] - b[2]][:functions, :functions, 3:, 3:]
            block = -np.einsum(
                "a,c,xy,acyz,zw->axcw", norm, norm, root, k.real, stiffness @ np.linalg.inv(root)
            )
            q[i * size : (i + 1) * size, j * size : (j + 1) * size] = block.reshape(size, size)
    return q


def main() -> int:
    rng = np.random.default_rng(1)
    rows = []
    for n, degree in CASES:
        q = projector(n, degree)
        spectrum = np.linalg.eigvalsh(0.5 * (q + q.T))
        per_cell = len(q) // n**3
        row: dict = {
            "cells_across": n,
            "degree": degree,
            "asymmetry": float(np.abs(q - q.T).max()),
            "spectrum": [float(spectrum[0]), float(spectrum[-1])],
            "inverse": [],
        }
        for soft, stiff in RATIOS:
            norms = []
            for draw in range(4):
                ratio = rng.uniform(soft, stiff, n**3) if draw < 2 else rng.choice([soft, stiff], n**3)
                s = np.repeat(ratio - 1.0, per_cell)
                norms.append(float(np.linalg.norm(np.linalg.inv(np.eye(len(q)) + q * s), 2)))
            bound = 1.0 + max(1.0 - soft, stiff - 1.0) / min(soft, 1.0)
            row["inverse"].append({"ratios": [soft, stiff], "largest_norm": max(norms), "bound": bound})
        rows.append(row)
        print(f"{n} across, degree {degree}: asymmetry {row['asymmetry']:.0e}, spectrum {spectrum[0]:.4f} to {spectrum[-1]:.6f}; "
              + ", ".join(f"{r['ratios']}: {r['largest_norm']:.2f} <= {r['bound']:.1f}" for r in row["inverse"]), flush=True)  # fmt: skip
    Path(__file__).with_suffix(".json").write_text(json.dumps({"rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
