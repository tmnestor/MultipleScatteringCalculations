"""The costs the Legendre and Coupling papers quote: how they are totalled, and that their records are complete.

No timing is asserted, since it belongs to the machine; what is checked is the arithmetic of the totals, that
the one-off cost of the touching blocks is measured with the stored moments set aside, and that each stored
record holds every grid, route and block the papers' tables use.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import measure_frequency_sweep_cost as sweep  # noqa: E402
import measure_galerkin_near_blocks as near  # noqa: E402
import measure_legendre_cell_sweep as cell  # noqa: E402
import timing_record  # noqa: E402

CONDITIONS = {"date", "processor", "cores", "blas", "blas_threads", "python", "numpy"}


def stored(name: str) -> dict:
    return json.loads((SCRIPTS / f"{name}.json").read_text())


def test_route_totals_and_comparison() -> None:
    quadrature = sweep.route(0.0, [1.0, 3.0])
    series = sweep.route(100.0, [0.5, 0.5])
    assert quadrature["total_256_s"] == 512.0
    assert series["total_1024_s"] == 100.0 + 512.0
    against = sweep.compare(quadrature, series)
    assert against["times_cheaper_256"] == pytest.approx(512.0 / 228.0)
    assert against["times_cheaper_1024"] == pytest.approx(2048.0 / 612.0)
    assert against["recovered_after_frequencies"] == pytest.approx(100.0 / 1.5)


def test_worst_difference_is_relative_to_each_block() -> None:
    small, large = np.array([1e-6, 0.0]), np.array([1e6, 0.0])
    a = {(0, 0, 0): large, (1, 0, 0): small * 1.5}
    assert sweep.worst_difference(a, {(0, 0, 0): large, (1, 0, 0): small}) == pytest.approx(0.5)


def test_record_is_written_beside_the_script(tmp_path: Path) -> None:
    path = timing_record.write_record(str(tmp_path / "measure_x.py"), {"value": 1.5})
    assert path == (tmp_path / "measure_x.json").resolve()
    assert json.loads(path.read_text()) == {"script": "measure_x.py", "value": 1.5}
    assert set(timing_record.machine_record()) == CONDITIONS


def test_one_off_cost_is_measured_without_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    from cubic_scattering.graded_voxel import blocks

    seen: list[dict | None] = []
    real = blocks._near_store

    def note_the_store(*_args: object, **_kwargs: object) -> None:
        seen.append(blocks._near_store())

    monkeypatch.setattr(blocks, "near_block_series", note_the_store)
    cost = near.one_off_cost()
    assert seen == [None] * 8  # four contact geometries at two degrees, none with the store
    assert blocks._near_store is real
    assert cost["ks_h"] == pytest.approx(0.0625)
    assert set(cost["seconds"]) == {f"{c}_{n}" for c in near.CELLS for n in near.OFFSETS}


def test_cost_per_call_times_every_point_in_each_repeat() -> None:
    points = np.linspace(0.0, 1.0, 5)
    calls: list[float] = []
    assert len(cell.cost_per_call(calls.append, points)) == cell.REPEATS
    assert calls == list(points) * cell.REPEATS


def test_frequency_sweep_record() -> None:
    record = stored("measure_frequency_sweep_cost")
    assert set(record["machine"]) == CONDITIONS
    assert [g["n_sub"] for g in record["grids"]] == [6, 10, 14]
    for grid in record["grids"]:
        routes = grid["routes"]
        assert (
            sweep.compare(routes["legendre_quadrature"], routes["legendre_series"])
            == (grid["legendre_series_against_quadrature"])
        )
        assert max(grid["legendre_series_minus_quadrature"]) < 1e-11


def test_cell_sweep_record() -> None:
    record = stored("measure_legendre_cell_sweep")
    assert set(record["machine"]) == CONDITIONS
    assert record["one_off"]["moments"] == 223
    assert set(record["cost"]) == {
        "quadrature",
        "package_series",
        "closed_form_36x36",
        "closed_form_irreps",
    }
    errors = {row["kh"]: row["error_to_n6"] for row in record["accuracy_against_quadrature"]}
    assert errors[0.2] == pytest.approx(3.5e-9, rel=0.05)


def test_near_block_record() -> None:
    record = stored("measure_galerkin_near_blocks")
    assert set(record["machine"]) == CONDITIONS
    assert record["one_off"]["total_s"] == pytest.approx(sum(record["one_off"]["seconds"].values()))
    held = {(row["ks_h"], row["cell"], row["contact"]) for row in record["blocks"]}
    assert held == {(k, c, n) for k in (0.0625, 0.5) for c in near.CELLS for n in near.OFFSETS}
