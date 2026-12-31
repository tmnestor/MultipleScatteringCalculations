"""Estimate: the size, time and price of a comparison with SPECFEM3D for a body at a welded interface.

The research review (docs/2026-12-24-research-review.md, 10.1) asks whether the solver for a stratified background can be compared with an
independent code. This script holds the numbers of that feasibility study. Nothing here runs SPECFEM3D.

- *Our side.* One product of the matrix-free operator on 24 x 24 cells in 16 layers is measured in a fresh process, with
  ``measure_interface_matrix_free_scaling.py 24 16 0`` (corrections within small radii, omega h / beta = 1/6), and multiplied by the
  products that GMRES has needed (``data/interface_matrix_free_downup.jsonl``, contrast of 30 %).
- *Their side.* The mesh follows from three choices: the elements per shortest S wavelength, the time window, and the distance to the
  boundary. ``strict`` puts the boundary so far away that nothing that leaves the body can come back inside the window. ``absorbing``
  trusts the absorbing boundary instead.
- *The speed of SPECFEM3D* comes from one published run (NVIDIA's guide for the Grace processor: 10,000 steps in 991 s on 144 cores). Its
  mesh has one doubling layer; the elements are counted from its mesh file, leaving out the doubling layer, so the speed is a little low.
  It is for single precision and another processor. The times are therefore good to a factor of a few, not better.
- *Prices* are AWS's on-demand prices for Linux in Sydney, read from its public price list on 31 December 2026, in US dollars an hour.

Writes estimate_layered_comparison.json (about seven minutes, nearly all of it the measured product; a stored product is not repeated).

Run:  PYTHONPATH=.:scripts python scripts/estimate_layered_comparison.py
"""

import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "estimate_layered_comparison.json"
SOLVES = HERE / "data" / "interface_matrix_free_downup.jsonl"

#: the media on the two sides of the interface: P and S speeds (km/s) and density (g/cm3), those of the solver's own measurements
ABOVE, BELOW = (5.0, 3.0, 2.5), (6.5, 3.6, 2.8)
HALF_WIDTH = 0.05  # km, of a cell
ACROSS, LAYERS = 24, 16  # cells
#: omega h / beta in the slower medium; one run in time gives all of them
FREQUENCIES = (1 / 6, 1 / 3, 1 / 2)
#: elements (of 5 x 5 x 5 points) per shortest S wavelength
ELEMENTS_PER_WAVELENGTH = 2.0
WINDOW = 4.0  # s, from the wave's arrival at the body to the end of what is compared
ABSORBING_MARGIN = 3.0  # km, from the body to the boundary when the absorbing boundary is trusted
COURANT = 0.5
FIRST_GAP = 0.5 * (
    1.0 - math.sqrt(3.0 / 7.0)
)  # between the first two of five Gauss-Lobatto points, over the element

#: the published run: elements without the doubling layer, steps, seconds, cores
GRACE = {"elements": 448 * 576 * 4 + 224 * 288 * 10, "steps": 10_000, "seconds": 991.0, "cores": 144}
#: US$ an hour, cores (of a GPU instance: the host's virtual cores), memory in GB
INSTANCES = {
    "r7g.2xlarge": (0.513, 8, 64),
    "r8g.4xlarge": (1.130, 16, 128),
    "c8g.8xlarge": (1.661, 32, 64),
    "g6.xlarge": (1.046, 4, 16),
    "g6.2xlarge": (1.271, 8, 32),
}


def mesh(margin: float) -> dict:
    """Elements, steps and memory of one run in a cube whose sides are ``margin`` (km) from the body."""
    width = 2.0 * HALF_WIDTH * ACROSS
    top = max(FREQUENCIES) * ABOVE[1] / HALF_WIDTH / (2.0 * math.pi)  # Hz
    size = ABOVE[1] / top / ELEMENTS_PER_WAVELENGTH
    side = math.ceil((width + 2.0 * margin) / size)
    step = COURANT * FIRST_GAP * size / BELOW[0]
    crossing = (width + 2.0 * margin) / ABOVE[
        0
    ]  # s, for the wave to reach the body from the boundary and leave
    elements, points = side**3, (4 * side + 1) ** 3
    # per element: ten geometric factors, two moduli and the numbering at 5^3 points (128 with padding); per point: displacement,
    # velocity, acceleration and mass (three each), and what the solver adds is not counted
    single = 4.0 * (13 * 128 * elements + 12 * points) / 1e9
    return {
        "margin_km": margin,
        "highest_Hz": top,
        "element_km": size,
        "elements": elements,
        "steps": math.ceil((crossing + WINDOW) / step),
        "single_GB": single,
        "double_GB": 2.0 * single,
    }


def product() -> dict:
    """The measured product: from the record if it is there, else measured in a fresh process."""
    if OUT.exists() and "product" in (record := json.loads(OUT.read_text())):
        return record["product"]
    script = HERE / "measure_interface_matrix_free_scaling.py"
    run = subprocess.run(
        [sys.executable, script, str(ACROSS), str(LAYERS), "0"], check=True, capture_output=True, text=True
    )
    return json.loads(next(line for line in run.stdout.splitlines() if line.startswith("{")))


def main() -> None:
    speed = GRACE["elements"] * GRACE["steps"] / GRACE["seconds"] / GRACE["cores"]
    runs = {"strict": mesh(WINDOW * BELOW[0] / 2.0), "absorbing": mesh(ABSORBING_MARGIN)}
    for r in runs.values():
        r["hours"] = {
            name: r["elements"] * r["steps"] / speed / cores / 3600.0
            for name, (_, cores, _) in INSTANCES.items()
            if not name.startswith("g")
        }
        r["dollars"] = {name: h * INSTANCES[name][0] for name, h in r["hours"].items()}
    solves = [r for r in map(json.loads, SOLVES.read_text().splitlines()) if r["contrast"] == 0.3]
    products = [r["outer"] for r in solves if r["run"] == "block-Jacobi"]
    ours = product()
    minutes = [n * ours["product_s"] / 60.0 for n in (min(products), max(products))]
    record = {
        "body_km": [2.0 * HALF_WIDTH * ACROSS, 2.0 * HALF_WIDTH * LAYERS],
        "S_wavelengths_across": [f * ACROSS / math.pi for f in FREQUENCIES],
        "product": ours,
        "products_per_solve": [min(products), max(products)],
        "iteration_minutes": minutes,
        "set_up_minutes": [
            r["setup_s"] / 60.0
            for r in (min(solves, key=lambda r: r["setup_s"]), max(solves, key=lambda r: r["setup_s"]))
        ],
        "element_steps_per_core_second": speed,
        "specfem": runs,
        "instances": INSTANCES,
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
