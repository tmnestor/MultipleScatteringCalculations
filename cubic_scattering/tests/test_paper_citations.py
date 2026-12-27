"""Code cites the live papers by label, never by number, and every label it cites exists.

An equation or section number changes whenever something is moved in a paper; its label does not. A citation
names the paper and then the labels, for example "Error paper, sec:gain and app:pointcell", or the paper's
folder and a label, which may then be in any paper of that folder. The label may be in the paper or in its
supplement, which share a folder and no label.
Archived papers are frozen, so their numbers are left alone.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Each live paper: its folder, then the paper and, where it has one, its supplement.
FILES = {
    "Error": ("PolynomialVoxelError", ["PolynomialVoxelError.tex", "Supplement.tex"]),
    "Integrals": ("ExactCouplingIntegrals", ["PolynomialCubeIntegrals.tex", "Supplement.tex"]),
    "Legendre": ("LegendreCellTMatrix", ["LegendreCellTMatrix.tex"]),
    "Coupling": ("ExactCouplingIntegrals", ["ExactCouplingIntegrals.tex"]),
    "Interface": ("InterfaceCouplingIntegrals", ["InterfaceCouplingIntegrals.tex"]),
}
PAPERS = {name: folder for name, (folder, _) in FILES.items()}
LABEL = r"(?:sec|eq|app|tab|fig):[A-Za-z][A-Za-z0-9_]*"
NUMBER = (
    r"(?:(?:Eqs?\.|[Ee]quations?|[Ss]ections?|Tables?|Appendix|Fig(?:ure)?s?\.?)\s*\(?|§\s*)(?:\d+|[A-J]\b)"
)
NAMED = (
    rf"(?:the )?(?P<name>{'|'.join(PAPERS)}) paper(?:'s)?|LatexPDFs/(?P<folder>{'|'.join(PAPERS.values())})"
)
CITATION = re.compile(
    rf"(?:{NAMED})[,;]?\s+(?:(?:Eq|Fig|Table|Section)s?\.?\s+)?(?P<labels>`?{LABEL}`?(?:(?:,|,? and)\s+`?{LABEL}`?)*)"
)
NUMBERED = re.compile(rf"(?:{NAMED})[,;]?\s+{NUMBER}")


def unwrapped(text: str) -> str:
    """The text with each line break, and the comment mark after it, replaced by one space."""
    return re.sub(r"\s*\n[ \t]*(?:#+:?[ \t]*)?", " ", text)


def cited(text: str) -> list[tuple[str, str]]:
    """(name of the paper, or its folder where that is what is cited, and label) for every label cited."""
    return [
        (m["folder"] or m["name"], label)
        for m in CITATION.finditer(unwrapped(text))
        for label in re.findall(LABEL, m["labels"])
    ]


def numbered(text: str) -> list[str]:
    return [m.group() for m in NUMBERED.finditer(unwrapped(text))]


@pytest.fixture(scope="module")
def sources() -> dict[str, str]:
    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "cubic_scattering",
            "scripts",
            "Mathematica",
            "LatexPDFs/README.md",
            "README.md",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    kept = [f for f in listed if f.endswith((".py", ".yml", ".wl", ".f90", ".md")) and (ROOT / f).exists()]
    return {f: (ROOT / f).read_text() for f in kept if f != f"cubic_scattering/tests/{Path(__file__).name}"}


def test_the_patterns_find_wrapped_citations() -> None:
    assert numbered("the scheme (Error paper,\n  # Section 6)") == ["Error paper, Section 6"]
    assert numbered("the Error paper's Eq. 16") == ["the Error paper's Eq. 16"]
    assert numbered("LatexPDFs/InterfaceCouplingIntegrals, Table 1") == [
        "LatexPDFs/InterfaceCouplingIntegrals, Table 1"
    ]
    assert cited("(Error paper, Table tab:deg2)") == [("Error", "tab:deg2")]
    assert cited("LatexPDFs/ExactCouplingIntegrals, sec:sweep") == [("ExactCouplingIntegrals", "sec:sweep")]
    assert numbered("the continuum-limit paper (section 6)") == []
    assert cited("(Error paper, `sec:gain` and\n  `app:pointcell`)") == [
        ("Error", "sec:gain"),
        ("Error", "app:pointcell"),
    ]


def test_no_live_paper_is_cited_by_number(sources: dict[str, str]) -> None:
    found = {f: hits for f, text in sources.items() if (hits := numbered(text))}
    assert not found, f"cite the label instead of the number, e.g. 'Error paper, sec:gain': {found}"


def labels_of(name: str) -> list[str]:
    """Every label in the paper and, where it has one, its supplement."""
    folder, files = FILES[name]
    texts = [(ROOT / "LatexPDFs" / folder / f).read_text() for f in files]
    return [label for text in texts for label in re.findall(r"\\label\{([^}]+)\}", text)]


@pytest.mark.parametrize(
    ("name", "one_of_each"),
    [("Error", {"eq:errorR", "eq:firstorder"}), ("Integrals", {"eq:kseries", "eq:edgerec"})],
)
def test_paper_and_supplement_share_no_label(name: str, one_of_each: set[str]) -> None:
    labels = labels_of(name)
    assert one_of_each <= set(labels), "one from the paper, one from its supplement"
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    assert not repeated, (
        f"each file reads the other's numbers, so a repeated label is ambiguous: {repeated}"
    )


def test_every_cited_label_exists(sources: dict[str, str]) -> None:
    labels: dict[str, set[str]] = {name: set(labels_of(name)) for name in FILES}
    for name, folder in PAPERS.items():
        labels.setdefault(folder, set()).update(labels[name])
    found = [(f, paper, label) for f, text in sources.items() for paper, label in cited(text)]
    assert len(found) >= 20, "the pattern no longer finds the citations"
    missing = [c for c in found if c[2] not in labels[c[1]]]
    assert not missing, f"labels that are in neither the paper nor its supplement: {missing}"
