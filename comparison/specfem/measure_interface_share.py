"""How much of the field scattered by the body across the interface is due to the coupling of its cells, and to the interface in that coupling.

The agreement with SPECFEM3D (compare_body.py) tests the reflected and transmitted coupling blocks only as far as they matter. Here our solver
takes the same body on 18 cells across with parts of the coupling left out, and the change of the scattered field at the receivers is measured:

- ``interface``: the reflected and transmitted blocks are left out. Cells on one side act on one another through the whole space of their own
  medium, and cells on opposite sides not at all.
- ``all``: no cell acts on another nor on itself; every cell scatters the field of the two half-spaces (single scattering).

The incident field and the radiation from the cells to the receivers keep the interface in both, so that what is measured is the coupling alone.

Run:  PYTHONPATH=.:scripts:comparison/specfem OMP_NUM_THREADS=8 python -u comparison/specfem/measure_interface_share.py
Reads solve_body.json for the complete solution; writes measure_interface_share.json. About ten minutes.
"""

import json

import numpy as np
import solve_body as sb
from compare_body import our_fields, size
from make_case import HERE, load
from numpy.typing import NDArray

from cubic_scattering import interface_solver as iso

OUT = HERE / "measure_interface_share.json"
ACROSS = 18


class Nothing:
    """Stands in for a part of the plane-wave product: no field from any source."""

    def __init__(self, n_field: int) -> None:
        self.n_field = n_field

    def apply(self, sources: dict[int, NDArray]) -> dict[int, NDArray]:
        return {z: np.zeros((*s.shape[:2], self.n_field, 9), dtype=complex) for z, s in sources.items()}


def without_interface(op: iso.MatrixFreeOperator) -> iso.MatrixFreeOperator:
    """The product with the plane-wave part and the corrections of the interface left out."""
    op.low = op.high = Nothing(op.na)
    op.stencils = {}
    return op


def without_coupling(op: iso.MatrixFreeOperator) -> iso.MatrixFreeOperator:
    """The product with every coupling left out: the solution is the incident field in the cells."""
    without_interface(op)
    op.sides = []
    return op


def main() -> None:
    config = load()
    full = our_fields(config)[ACROSS]
    couplings = sb.set_up(config, ACROSS)
    print("set up", flush=True)
    build = iso.MatrixFreeOperator
    record: dict = {"cells_across": ACROSS, "frequencies_Hz": config["frequencies"]}
    for name, strip in (("all", without_coupling), ("interface", without_interface)):
        iso.MatrixFreeOperator = lambda *a, _strip=strip, **k: _strip(build(*a, **k))  # type: ignore[misc,assignment]
        try:
            u = np.array([sb.scattered(couplings, config, ACROSS, f)[0] for f in config["frequencies"]])
        finally:
            iso.MatrixFreeOperator = build  # type: ignore[misc]
        record[f"change_without_{name}"] = (size(u - full) / size(full)).tolist()
        print(name, record[f"change_without_{name}"], flush=True)
        OUT.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
