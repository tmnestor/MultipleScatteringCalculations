"""The two papers' abstracts: at most 250 words, and every measured number in them is that of a stored record.

Every table and figure of either paper or its supplement is also mentioned in the text around it.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
PAPERS = {
    "Error": ROOT / "LatexPDFs" / "PolynomialVoxelError" / "PolynomialVoxelError.tex",
    "Integrals": ROOT / "LatexPDFs" / "ExactCouplingIntegrals" / "PolynomialCubeIntegrals.tex",
}
WORDS = 250


def source(path: Path) -> str:
    """The TeX source without its comments."""
    return re.sub(r"(?<!\\)%.*", "", path.read_text())


def abstract(name: str) -> str:
    found = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source(PAPERS[name]), re.S)
    assert found, f"{name}: no abstract"
    return " ".join(found.group(1).replace("\\noindent", "").split())


def record(name: str):
    return json.loads((SCRIPTS / name).read_text())


def floats_not_mentioned(text: str) -> list[str]:
    """The labels of the tables and figures that the text outside every table and figure does not cite."""
    pattern = r"\\begin\{(figure|table)\}.*?\\end\{\1\}"
    outside = re.sub(pattern, "", text, flags=re.S)
    labels = [
        label
        for m in re.finditer(pattern, text, re.S)
        for label in re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", m.group())
    ]
    assert labels, "no labelled table or figure found"
    return [label for label in labels if f"{{{label}}}" not in outside]


@pytest.mark.parametrize("name", PAPERS)
def test_an_abstract_has_at_most_250_words(name: str) -> None:
    text = re.sub(r"\$[^$]*\$", "formula", abstract(name))  # a formula counts as one word
    assert 150 < len(text.split()) <= WORDS


@pytest.mark.parametrize("name", PAPERS)
def test_keywords_and_highlights_fit_the_journals(name: str) -> None:
    """One to seven keywords; three to five highlights of at most 85 characters each, spaces included."""
    found = re.search(r"\\textbf\{Keywords:\}(.*?)\n\n", source(PAPERS[name]), re.S)
    assert found, f"{name}: no keywords"
    assert 1 <= len(found.group(1).split(";")) <= 7
    highlights = PAPERS[name].with_name("highlights.txt").read_text().splitlines()
    assert 3 <= len(highlights) <= 5
    assert [h for h in highlights if not 0 < len(h) <= 85] == []


@pytest.mark.parametrize("name", PAPERS)
def test_every_table_and_figure_is_mentioned_in_its_own_text(name: str) -> None:
    for path in (PAPERS[name], PAPERS[name].with_name("Supplement.tex")):
        assert floats_not_mentioned(source(path)) == [], path.name


def test_a_table_that_only_a_caption_cites_is_found() -> None:
    table = r"\begin{table}\caption{See \ref{tab:a}}\label{tab:a}\end{table}"
    assert floats_not_mentioned(table) == ["tab:a"]
    assert floats_not_mentioned(table + r" Table~\ref{tab:a} shows") == []


def test_integrals_abstract_accuracy() -> None:
    text = abstract("Integrals")
    assert r"$4\times10^{-15}$" in text and "at every contact" in text
    rows = record("gate_galerkin_corner_reference.json")["rows"]
    assert {r["contact"] for r in rows} == {"corner", "edge", "face"}
    assert 3e-15 < max(r["routes"]["series"]["error"] for r in rows) <= 4e-15
    rows = record("audit_self_face_contact.json")["against_offset_reference"]
    assert {r["contact"] for r in rows} == {"self", "face"}
    assert max(r["block"]["stable"] for r in rows) <= 4e-15


def test_integrals_abstract_sphere() -> None:
    assert r"$12$ cells of degree two" in abstract("Integrals")
    assert r"$2\times10^{-7}$" in abstract("Integrals")
    powers = record("measure_graded_sphere_legendre_series.json")["sequences"]["p2r2"]
    assert sorted(powers) == [f"ka{q}" for q in range(2, 8)]
    errors = [s["error"][s["n"].index(12)] for s in powers.values()]
    assert 1.5e-7 < max(errors) <= 2e-7


def test_integrals_abstract_makes_no_claim_of_speed() -> None:
    """Against a quadrature that repeats nothing the sweep gains 1.2 to 1.4 times at most: no headline."""
    assert "times less" not in abstract("Integrals")
    assert "cost" not in PAPERS["Integrals"].with_name("highlights.txt").read_text()
    text = " ".join(source(PAPERS["Integrals"]).split())
    assert "cheaper than quadrature by a factor of $1.2$ to $1.4$" in text
    grids = record("measure_sweep_against_fastest_quadrature.json")["grids"]
    long = [g["sweeps"]["1024"]["quadrature_over_series"] for g in grids]
    assert (round(min(long), 1), round(max(long), 1)) == (1.2, 1.4)
    short = [1.0 / g["sweeps"]["256"]["quadrature_over_series"] for g in grids]
    assert 2.0 < min(short) and max(short) < 3.0  # two to three times dearer


def test_integrals_abstract_irregular_body() -> None:
    assert r"agree to $10^{-3}$ of the peak" in abstract("Integrals")
    rows = record("measure_irregular_body.json")["sections"]["versions"]
    assert 9e-4 < max(r["difference_over_peak"] for r in rows) < 1e-3


def test_error_abstract_choice_of_degree() -> None:
    assert "the best of three degrees at equal unknowns in $44$ of $45$ comparisons" in abstract("Error")
    budgets = [b for body in record("analyse_degree_vs_size.json") for b in body["budgets"]]
    named = sum(b["winner_solved"] == b["winner_predicted"] for b in budgets)
    assert (named, len(budgets)) == (44, 45)
