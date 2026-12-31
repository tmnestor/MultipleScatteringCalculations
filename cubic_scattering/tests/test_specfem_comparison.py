"""The inputs and the exact answers of the comparison with SPECFEM3D (comparison/specfem)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in ("scripts", "comparison/specfem"):
    sys.path.insert(0, str(ROOT / extra))

import check_exact  # noqa: E402
import make_case  # noqa: E402


@pytest.fixture
def config() -> dict:
    return make_case.load()


def test_every_run_can_be_written(config, tmp_path, monkeypatch):
    monkeypatch.setattr(make_case, "folder", lambda name, n, step: tmp_path / f"{name}_{n}_{step}")
    for name, case in config["cases"].items():
        for elements, step in case["runs"]:
            data = make_case.write(config, name, elements, step) / "DATA"
            keys = dict(line.split("=", 1) for line in (data / "Par_file").read_text().splitlines())
            keys = {k.strip(): v.strip() for k, v in keys.items()}
            assert float(keys["DT"].replace("d", "e")) * int(keys["NSTEP"]) == pytest.approx(
                case["duration"], rel=1e-3
            )
            assert keys["STACEY_INSTEAD_OF_FREE_SURFACE"] == ".true."
            assert len((data / "STATIONS").read_text().splitlines()) == len(
                config["receivers"][case["receivers"]]
            )
            assert len((data / "body.txt").read_text().split()) == 10


def test_a_body_and_its_background_share_mesh_wave_and_receivers(config):
    pairs = [
        (case, config["cases"][case["background"]])
        for case in config["cases"].values()
        if case["background"]
    ]
    assert len(pairs) == 4
    for body, background in pairs:
        assert body["body"] is not None and background["body"] is None
        for key in (
            "lower",
            "upper",
            "wave",
            "take_off",
            "receivers",
            "half_side",
            "arrival",
            "duration",
            "runs",
        ):
            assert body[key] == background[key]


def test_the_pulse_passes_the_origin_at_the_stated_time(config, tmp_path, monkeypatch):
    monkeypatch.setattr(make_case, "folder", lambda name, *_: tmp_path / name)
    data = make_case.write(config, "flat-SV", 24, 0.004) / "DATA"
    rows = {line.split()[0]: line.split()[1:] for line in (data / "FKMODEL").read_text().splitlines()}
    slowness = math.sin(math.radians(20.0)) / config["media"]["above"]["beta"]
    assert -slowness * float(rows["ORIGIN_WAVEFRONT"][0]) == pytest.approx(
        config["cases"]["flat-SV"]["arrival"], rel=1e-6
    )


def test_the_nominal_top_of_the_layers_lies_above_the_mesh(config, tmp_path, monkeypatch):
    """At the height of the mesh's top, points that round upwards would be given the field at z = 0."""
    monkeypatch.setattr(make_case, "folder", lambda name, *_: tmp_path / name)
    for name, case in config["cases"].items():
        text = (make_case.write(config, name, 24, 0.004) / "DATA" / "FKMODEL").read_text()
        (top,) = [float(line.split()[-1]) for line in text.splitlines() if line.startswith("LAYER 1 ")]
        assert top >= 1.5 * case["half_side"]


def test_elements_that_cannot_be_shared_are_refused(config):
    with pytest.raises(
        ValueError, match=r"cannot be shared out.*Where:.*cases\.yml.*Should look like:.*Fix:"
    ):
        make_case.write(config, "flat-P", 26, 0.004)


def test_a_missing_key_is_refused(tmp_path, monkeypatch):
    text = (make_case.HERE / "cases.yml").read_text().replace("    take_off: 20.0\n", "", 1)
    (tmp_path / "cases.yml").write_text(text)
    monkeypatch.setattr(make_case, "HERE", tmp_path)
    with pytest.raises(ValueError, match=r"take_off.*Where:.*Should look like:.*Fix:"):
        make_case.load()


@pytest.mark.parametrize("name", ["flat-P", "flat-SV"])
def test_the_exact_field_is_continuous_across_the_interface(config, name, monkeypatch):
    points = np.array([[300.0, 200.0, -1e-6], [300.0, 200.0, 1e-6]])
    monkeypatch.setattr(check_exact, "receivers", lambda *_: points)
    check_exact.exact.cache_clear()
    u = check_exact.exact(name)
    check_exact.exact.cache_clear()
    assert np.linalg.norm(u[:, 0] - u[:, 1]) < 1e-6 * np.linalg.norm(u)


@pytest.mark.parametrize(("name", "along"), [("flat-P", True), ("flat-SV", False)])
def test_the_exact_field_without_a_contrast_is_the_incident_wave(config, name, along, monkeypatch):
    config["cases"][name]["upper"] = config["cases"][name]["lower"]
    monkeypatch.setattr(check_exact, "load", lambda: config)
    check_exact.exact.cache_clear()
    u = check_exact.exact(name)
    check_exact.exact.cache_clear()
    angle = math.radians(20.0)
    way = np.array([math.sin(angle), 0.0, math.cos(angle)])
    speed = config["media"]["above"]["alpha" if along else "beta"]
    x = check_exact.receivers(config, name)
    for f, frequency in enumerate(config["frequencies"]):
        omega = 2.0 * math.pi * frequency
        amplitude = np.linalg.norm(u[f], axis=1)
        assert amplitude == pytest.approx(
            abs(check_exact.incident_spectrum(config, name, frequency)), rel=1e-9
        )
        projection = np.abs(u[f] @ way)
        assert projection == pytest.approx(amplitude if along else 0.0 * amplitude, abs=1e-9)
        phase = u[f, :, 0] / u[f, 0, 0]
        assert np.abs(phase - np.exp(1j * omega * (x - x[0]) @ way / speed)).max() < 1e-9


def test_the_transform_recovers_the_incident_pulse(config, tmp_path, monkeypatch):
    """A record holding the pulse itself gives the spectrum with which the exact fields are multiplied."""
    step = 0.004
    case = config["cases"]["flat-P"]
    t = step * np.arange(round(case["duration"] / step))
    w = config["pulse_width"]
    pulse = (
        make_case.resampling(config, step)
        * np.exp(-(((t - case["arrival"]) / w) ** 2))
        / (w * math.sqrt(math.pi))
    )
    (tmp_path / "OUTPUT_FILES").mkdir()
    for i in range(len(check_exact.receivers(config, "flat-P"))):
        for c in check_exact.COMPONENTS:
            np.savetxt(tmp_path / "OUTPUT_FILES" / f"XX.R{i:02d}.FX{c}.semd", np.column_stack([t, pulse]))
    monkeypatch.setattr(check_exact, "folder", lambda *_: tmp_path)
    u = check_exact.spectra(config, "flat-P", 24, step)
    for f, frequency in enumerate(config["frequencies"]):
        assert np.abs(u[f] - check_exact.incident_spectrum(config, "flat-P", frequency)).max() < 1e-6


def test_the_stored_results_cover_every_run(config):
    folder = ROOT / "comparison/specfem"
    runs = {
        (name, n, float(step))
        for name, case in config["cases"].items()
        if case["reference"] == "exact"
        for n, step in case["runs"]
    }
    rows = json.loads((folder / "check_exact.json").read_text())["rows"]
    assert runs == {(r["case"], r["elements"], float(r["step"])) for r in rows if float(r["step"]) > 0}
    assert len(json.loads((folder / "check_exact_times.json").read_text())["runs"]) == len(runs)
