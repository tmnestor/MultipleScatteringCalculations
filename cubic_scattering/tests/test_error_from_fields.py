"""The size of the error in three dimensions from the exact fields (scripts/measure_error_from_fields.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering import MaterialContrast

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import measure_error_from_fields as measure  # noqa: E402

OMEGA = 2.0 * measure.REF.beta / measure.RADIUS
PAPER = SCRIPTS.parent / "LatexPDFs" / "PolynomialVoxelError" / "PolynomialVoxelError.tex"
NAMES = ("ka2_scale1", "ka2_scale8", "ka2_scale32", "ka2_scale-7", "ka4_scale8")


@pytest.mark.parametrize("wave", ["P", "S"])
def test_without_a_contrast_the_field_is_the_plane_wave(wave: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every radial function, the vector sums and the derivatives up to the third of the displacement."""
    coarse = measure.quadrature(3, 4)
    monkeypatch.setattr(measure, "quadrature", lambda: coarse)
    d = np.array([0.6, 0.8, 0.0])
    pol = d if wave == "P" else np.array([-0.8, 0.6, 0.0])
    k = OMEGA / (measure.REF.alpha if wave == "P" else measure.REF.beta) * d
    got = measure.Fields(measure.Interior(OMEGA, MaterialContrast(0.0, 0.0, 0.0), wave), d, pol)
    phase = np.exp(1j * got.points @ k)
    strain = 0.5j * (np.outer(k, pol) + np.outer(pol, k))
    size = np.linalg.norm(k)
    assert np.abs(got.u - phase[:, None] * pol).max() < 1e-7
    assert np.abs(got.e - phase[:, None, None] * strain).max() < 1e-6 * size
    assert np.abs(got.dde + np.einsum("m,i,j,ab->mijab", phase, k, k, strain)).max() < 1e-3 * size**3


def test_the_static_operator_on_a_lattice() -> None:
    """Gamma(n) C0 is a projector for each direction; the average over the plane keeps its trace and symmetry."""
    eye = np.eye(3)
    c0 = measure.LAM * np.einsum("ab,cd->abcd", eye, eye) + measure.MU * (
        np.einsum("ac,bd->abcd", eye, eye) + np.einsum("ad,bc->abcd", eye, eye)
    )
    p = np.einsum("abcd,cdef->abef", measure.gamma(np.array([1.0, 2.0, -0.5])), c0)
    assert np.allclose(np.einsum("abcd,cdef->abef", p, p), p)
    mean = np.einsum("abcd,cdef->abef", measure.lattice_gamma(0, 1, 40), c0)
    assert np.einsum("abab", mean) == pytest.approx(np.einsum("abab", p)) == pytest.approx(3.0)
    assert np.allclose(mean[0, 0, 0, 0], mean[1, 1, 1, 1])


@pytest.mark.parametrize("name", NAMES)
def test_the_record(name: str) -> None:
    """The fields give the far field; the error of the scheme tends to the prediction, as the square of the cell."""
    record = json.loads((SCRIPTS / f"measure_error_from_fields_{name}.json").read_text())
    assert record["amplitude_check"] < 1e-8
    for p, finest in ((0, 0.013), (1, 0.07)):
        rows = [r for r in record["scheme"] if r["p"] == p]
        misses = [r["largest_miss"] for r in rows]
        assert misses[-1] < finest
        fall = np.log(misses[-2] / misses[-1]) / np.log(rows[-1]["n"] / rows[-2]["n"])
        assert 1.6 < fall < 2.4


def test_the_paper_table_is_the_record() -> None:
    table = (
        PAPER.read_text().split(r"\label{tab:sizeany}")[1].split(r"\midrule")[1].split(r"\bottomrule")[0]
    )
    rows = [
        [float(c.strip(" $\\\n")) for c in line.split("&")] for line in table.splitlines() if "&" in line
    ]
    assert len(rows) == len(NAMES)
    for (ka, scale, nonlinear, *cells), name in zip(rows, NAMES, strict=True):
        record = json.loads((SCRIPTS / f"measure_error_from_fields_{name}.json").read_text())
        assert (ka, scale) == (record["ka_s"], record["scale"])
        assert nonlinear == float(f"{record['nonlinear_fraction']:.2g}")
        miss = {(r["p"], r["n"]): 100 * r["largest_miss"] for r in record["scheme"]}
        want = [miss[key] for key in ((0, 8), (0, 16), (0, 32), (1, 16), (1, 24))]
        assert cells == [float(f"{m:.2g}") for m in want]
