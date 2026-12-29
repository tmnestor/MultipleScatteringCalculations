"""Coordinates of the figure on cells cut by a sharp surface (``fig_cut_cell.tex`` of the Error paper).

Writes ``data_cutcell_ka<ka>_scale<s>.dat`` into the paper's figures folder: cells across the sphere and the solved
error with each treatment of the cut cells.  The averaged media (arithmetic, laminate, oblique) come from
``measure_cut_cell_sphere.json`` and the cells that end at the surface, with constant fields (part) and linear ones
(linear, nan on the grids not run), from ``measure_cut_element_sphere.json``, at the reach and sub-cells of REACH and SUB.

Run:  PYTHONPATH=. python scripts/plot_cut_cell_figure.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "LatexPDFs/PolynomialVoxelError/figures"
#: the cases drawn, (k_S a, multiple of the standard contrast)
CASES = ((0.5, 8.0), (2.0, 8.0))
RULES = ("arithmetic", "laminate", "oblique")
#: by the degree of the field
REACH, SUB = {0: 2, 1: 3}, {0: 4, 1: 8}


def table(ka: float, scale: float) -> list[dict]:
    """One row for each grid: across, the error under each rule, and the error of cells that end at the surface."""
    cases = json.loads((HERE / "measure_cut_cell_sphere.json").read_text())["cases"]
    case = next(c for c in cases if (c["ka_s"], c["contrast_scale"]) == (ka, scale))
    stored = json.loads((HERE / "measure_cut_element_sphere.json").read_text())["rows"]
    ends = {
        (r["degree"], r["across"]): r["error"]
        for r in stored
        if (r["ka_s"], r["contrast_scale"], r["reach"], r["s"])
        == (ka, scale, REACH[r["degree"]], SUB[r["degree"]])
    }
    averaged = {rule: {r["across"]: r["error"] for r in case["rules"][rule]["rows"]} for rule in RULES}
    return [
        {
            "n": n,
            **{rule: averaged[rule][n] for rule in RULES},
            "part": ends[0, n],
            "linear": ends.get((1, n), float("nan")),
        }
        for n in sorted(averaged["arithmetic"])
    ]


def main() -> None:
    """Write the coordinate files."""
    for ka, scale in CASES:
        rows = table(ka, scale)
        name = f"data_cutcell_ka{ka:g}_scale{scale:g}.dat"
        lines = [" ".join(rows[0]), *(" ".join(f"{v:.6g}" for v in row.values()) for row in rows)]
        (FIGURES / name).write_text("\n".join(lines) + "\n")
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
