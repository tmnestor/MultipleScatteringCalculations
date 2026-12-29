"""The two papers against the rules of the journals' guides for authors that a source file can break.

Journal of Computational Physics and Wave Motion, both read on 28 December 2026. The lengths of the abstract, the
keywords and the highlights are in ``test_abstracts.py``.
"""

import re
from pathlib import Path

import pytest

LATEX = Path(__file__).resolve().parents[2] / "LatexPDFs"
PAPERS = {
    "Error": (LATEX / "PolynomialVoxelError" / "PolynomialVoxelError.tex", "references.bib"),
    "Integrals": (
        LATEX / "ExactCouplingIntegrals" / "PolynomialCubeIntegrals.tex",
        "PolynomialCubeIntegrals.bib",
    ),
}
FLOAT = re.compile(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", re.S)


def source(path: Path) -> str:
    """The TeX source without its comments."""
    return re.sub(r"(?<!\\)%.*", "", path.read_text())


def cited_entries(name: str) -> dict[str, tuple[str, str]]:
    """Key: (type, body) of every entry that the paper or its supplement cites."""
    path, bib = PAPERS[name]
    text = source(path) + source(path.with_name("Supplement.tex"))
    keys = {
        k.strip()
        for m in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", text)
        for k in m.split(",")
    }
    entries = {
        k: (kind.lower(), body)
        for kind, k, body in re.findall(
            r"@(\w+)\{([^,\s]+),(.*?)\n\}", path.with_name(bib).read_text(), re.S
        )
    }
    assert len(keys) >= 40, "the pattern no longer finds the citations"
    assert keys <= set(entries), f"cited but not in the list: {sorted(keys - set(entries))}"
    return {k: entries[k] for k in sorted(keys)}


@pytest.mark.parametrize("name", PAPERS)
@pytest.mark.parametrize("kind", ["tab", "fig"])
def test_tables_and_figures_are_first_cited_in_the_order_of_their_numbers(name: str, kind: str) -> None:
    main = source(PAPERS[name][0]).split("\\appendix")[0]
    numbered = re.findall(rf"\\label\{{({kind}:[^}}]+)\}}", main)
    text = FLOAT.sub("", main)
    first = sorted(numbered, key=lambda label: text.index(f"{{{label}}}"))
    assert len(numbered) >= 5
    assert first == numbered


@pytest.mark.parametrize("name", PAPERS)
def test_each_appendix_numbers_its_own_equations_tables_and_figures(name: str) -> None:
    _, appendix = source(PAPERS[name][0]).split("\\appendix")
    before_first = appendix.split("\\section{")[0]
    for counter in ("equation", "table", "figure"):
        assert f"\\numberwithin{{{counter}}}{{section}}" in before_first


@pytest.mark.parametrize("name", PAPERS)
def test_the_end_matter_stands_between_the_appendices_and_the_references(name: str) -> None:
    text = source(PAPERS[name][0])
    heads = [
        "\\appendix",
        "\\section*{Data availability}",
        "\\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}",
        "\\section*{Funding}",
        "\\section*{Acknowledgments}",
        "\\bibliography{",
    ]
    places = [text.index(h) for h in heads]
    assert places == sorted(places)
    assert "\\section" not in text[places[4] + len(heads[4]) :], (
        "the acknowledgments come directly before the list"
    )


@pytest.mark.parametrize("name", PAPERS)
def test_every_article_cited_is_complete(name: str) -> None:
    wanted = ("author", "title", "journal", "volume", "pages", "year", "doi")
    short = {
        k: missing
        for k, (kind, body) in cited_entries(name).items()
        if kind == "article"
        and (missing := [f for f in wanted if not re.search(rf"^\s*{f}\s*=", body, re.M)])
    }
    assert not short, f"articles without a field the journal asks for: {short}"


@pytest.mark.parametrize("name", PAPERS)
def test_journal_names_are_abbreviated(name: str) -> None:
    journals = {
        k: m[1]
        for k, (_, body) in cited_entries(name).items()
        if (m := re.search(r"^\s*journal\s*=\s*\{(.*)\},?\s*$", body, re.M))
    }
    whole_words = re.compile(
        r"\b(?:Journal|International|Transactions|Review|Letters|Proceedings|Communications|Physical|Science)\b"
    )
    assert len(journals) >= 20
    assert not {k: j for k, j in journals.items() if whole_words.search(j)}


@pytest.mark.parametrize("name", PAPERS)
def test_a_preprint_is_marked_as_one_with_its_doi(name: str) -> None:
    for k, (kind, body) in cited_entries(name).items():
        if kind == "misc" and "arXiv" in body:
            assert "Preprint, arXiv:" in body and "10.48550/arXiv." in body, k


@pytest.mark.parametrize("name", PAPERS)
def test_each_figure_says_how_it_was_drawn(name: str) -> None:
    """The guides ask for it in every caption, and in the general statement, when a tool helped to draw a figure."""
    main = PAPERS[name][0]
    for path in (main, main.with_name("Supplement.tex")):
        figures = re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", path.read_text(), re.S)
        assert figures or path != main
        assert [f for f in figures if "written with the help of" not in " ".join(f.split())] == []
    text = main.read_text()
    statement = text[text.index(r"\paragraph{Manuscript preparation.}") :]
    assert "TikZ code" in statement and "Python script" in statement
