"""The coupling left out in comparison/specfem/measure_interface_share.py: the interface alone, or all of it."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for extra in ("scripts", "comparison/specfem"):
    sys.path.insert(0, str(ROOT / extra))

import measure_interface_share as mis  # noqa: E402

from cubic_scattering import interface_solver as iso  # noqa: E402

NA, N_SOURCE = 4, 10


class Interface:
    """An interface part that is there: a field that no right answer below contains."""

    def apply(self, sources):
        return {z: np.full((*s.shape[:2], NA, 9), 100.0 + 0j) for z, s in sources.items()}


def product(rng) -> Any:
    """Two by two cells in one layer on each side, with random whole-space blocks between the cells of a side."""
    op: Any = object.__new__(iso.MatrixFreeOperator)
    idx = np.array([(z, x, y) for z in (-1, 0) for x in (0, 1) for y in (0, 1)])
    op.na, op.n_source, op.shape, op.layers = NA, N_SOURCE, (2, 2), [-1, 0]
    op.pos = idx[:, 1:]
    op.by_layer = {z: np.flatnonzero(idx[:, 0] == z) for z in op.layers}
    op.low = op.high = Interface()
    op.stencils = {(-1, 0): [(0, 0, np.full((NA, N_SOURCE, 9, 9), 50.0 + 0j))]}
    op.blocks = {z: rng.normal(size=(NA * 9, N_SOURCE * 9, 3, 3)) + 0j for z in op.layers}
    op.sides = [
        ([z], {0: np.fft.fft2(k, axes=(2, 3)).reshape(NA * 9, N_SOURCE * 9, -1)}, None)
        for z, k in op.blocks.items()
    ]
    return op


def test_without_the_interface_each_side_couples_through_its_own_medium_alone():
    rng = np.random.default_rng(5)
    op = product(rng)
    src = rng.normal(size=(8, N_SOURCE * 9)) + 0j
    with_interface = op._convolve(src)
    got = mis.without_interface(op)._convolve(src).reshape(8, -1)
    want = np.zeros_like(got)
    for z, cells in op.by_layer.items():
        for m in cells:
            for n in cells:
                dx, dy = op.pos[m] - op.pos[n]
                want[m] += op.blocks[z][:, :, dx, dy] @ src[n]
    np.testing.assert_allclose(got, want, atol=1e-11)
    assert np.abs(with_interface.reshape(8, -1) - want).min() > 1.0


def test_without_any_coupling_no_cell_hears_another():
    rng = np.random.default_rng(6)
    op = mis.without_coupling(product(rng))
    assert not op._convolve(rng.normal(size=(8, N_SOURCE * 9)) + 0j).any()


def test_the_comparison_can_tell_whether_the_interface_is_in_the_coupling():
    """Leaving the interface out changes the field by much more than the two codes differ, at every frequency."""
    share = json.loads(mis.OUT.read_text())
    verdict = json.loads((mis.HERE / "compare_body.json").read_text())
    assert share["cells_across"] in verdict["grids"]
    assert share["frequencies_Hz"] == verdict["frequencies_Hz"]
    without = np.array(share["change_without_interface"])
    assert np.all(without > 5 * np.array(verdict["difference"]))
    assert np.all(np.array(share["change_without_all"]) > np.array(verdict["allowed"]))
