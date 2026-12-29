"""The moments of ``cut_cell._oblique_rule`` at degree one, tabulated over the directions of the normal.

One evaluation of the rule takes about 0.09 s and the surface term of ``cut_element`` needs it at the normal of every
sub-cell the surface cuts, so ``cut_cell.oblique_moments`` interpolates this table.  The nodes are the normals along
(a, b, 1), a <= b, on ``cut_cell.TABLE_NODES``; the symmetry of the cube gives the rest.  The rule does not depend on the
media.  The table is read by the package, so it is stored beside the module, in
``cubic_scattering/graded_voxel/oblique_rule_degree1.json``.

Run (a few seconds):  PYTHONPATH=. python scripts/tabulate_oblique_rule.py
"""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cubic_scattering.graded_voxel import cut_cell as cc  # noqa: E402


def row(node: tuple[float, float]) -> list[float]:
    """The distinct components at the normal along (a, b, 1)."""
    normal = np.array([*node, 1.0])
    second, fourth = cc._oblique_rule(tuple(normal / np.linalg.norm(normal)), degree=1)
    return [float(f"{second[c] if len(c) == 2 else fourth[c]:.12g}") for c in cc.TABLE_COMPONENTS]


def main() -> None:
    """Every node with a <= b."""
    nodes = [(a, b) for a, b in itertools.product(cc.TABLE_NODES, repeat=2) if a <= b]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(row, nodes))
    lines = ",\n".join(json.dumps(r) for r in rows)
    cc.TABLE.write_text(f"[\n{lines}\n]\n")
    print(f"{len(rows)} normals to {cc.TABLE.name}")


if __name__ == "__main__":
    main()
