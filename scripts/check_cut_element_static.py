"""The coupling between cells that end at a sphere's surface, against Eshelby's exact static strain.

The question.  How accurate are the blocks of ``graded_voxel.cut_element`` as a whole, apart from any solve?

The experiment.  A sphere holds a uniform stress source.  Its static strain is uniform and known in closed form
(Eshelby, 1957): -tr(tau) / (3 K + 4 G) for each normal strain under an isotropic source, and -beta / (2 G) times the
source under a shear, beta = 6 (K + 2 G) / (5 (3 K + 4 G)).  The uniform source is held exactly by the cells, so the
mean strain through the FFT product and the stored blocks differs from Eshelby's by the error of the blocks alone.
The frequency is k_S a = 1e-3, whose own effect is of order 1e-7.

Results go to ``check_cut_element_static.json``: for each degree, grid and s the relative error under an isotropic
source, a shear along the grid's axes (tau_00 = -tau_11) and a shear across them (tau_01).

Run (under a minute):  PYTHONPATH=. python -u scripts/check_cut_element_static.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cubic_scattering.effective_contrasts import ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel.cut_element import (  # noqa: E402
    ElementSystem,
    sphere_elements,
    wave_moments,
)

OUT = Path(__file__).with_suffix(".json")
REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
RADIUS, REACH = 10.0, 2
#: (degree, cells across, sub-cells along a side)
CASES = tuple((p, n, s) for p in (0, 1) for s in (2, 4) for n in (4, 8))


def errors(degree: int, n: int, s: int) -> dict[str, float]:
    """The relative error of the mean strain under the three sources."""
    elements = sphere_elements(RADIUS, n, s)
    system = ElementSystem(elements, 1e-3 * REF.beta / RADIUS, REF, degree, REACH)
    one = wave_moments(elements, system.basis, np.zeros(3)).real
    bulk = REF.lam + 2.0 * REF.mu / 3.0
    beta = 6.0 * (bulk + 2.0 * REF.mu) / (5.0 * (3.0 * bulk + 4.0 * REF.mu))
    shear = -beta / (2.0 * REF.mu)

    def strain(source: list[float]) -> np.ndarray:
        field = system.field(one[..., None] * np.array([0.0, 0.0, 0.0, *source], dtype=complex))
        return np.einsum("ia,iak->k", one, field).real[3:] / elements.volumes.sum()

    isotropic = strain([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])[0]
    along = strain([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    across = strain([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])[
        5
    ]  # a shear pair enters doubled, and its strain comes doubled
    return {
        "isotropic": float(isotropic * -(3.0 * bulk + 4.0 * REF.mu) - 1.0),
        "shear_along_axes": float((along[0] - along[1]) / (2.0 * shear) - 1.0),
        "shear_across_axes": float(across / (2.0 * shear) - 1.0),
    }


def main() -> None:
    """Every case."""
    rows = []
    for degree, n, s in CASES:
        rows.append({"degree": degree, "across": n, "s": s, "reach": REACH, **errors(degree, n, s)})
        print(" ".join(f"{k} {v:.3g}" for k, v in rows[-1].items()), flush=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
