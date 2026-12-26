"""Code cites the live papers by label, never by number, and every label it cites exists.

An equation or section number changes whenever something is moved in a paper; its label does not. A citation
names the paper and then the labels, for example "Error paper, sec:gain and app:pointcell", or the paper's
folder and a label. Archived papers are frozen, so their numbers are left alone.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAPERS = {
    "Error": "PolynomialVoxelError",
    "Legendre": "LegendreCellTMatrix",
    "Coupling": "ExactCouplingIntegrals",
    "Interface": "InterfaceCouplingIntegrals",
}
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
    """(folder of the paper, label) for every label cited after a live paper's name."""
    return [
        (m["folder"] or PAPERS[m["name"]], label)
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
    assert cited("(Error paper, Table tab:deg2)") == [("PolynomialVoxelError", "tab:deg2")]
    assert numbered("the continuum-limit paper (section 6)") == []
    assert cited("(Error paper, `sec:gain` and\n  `app:pointcell`)") == [
        ("PolynomialVoxelError", "sec:gain"),
        ("PolynomialVoxelError", "app:pointcell"),
    ]


def test_no_live_paper_is_cited_by_number(sources: dict[str, str]) -> None:
    found = {f: hits for f, text in sources.items() if (hits := numbered(text))}
    assert not found, f"cite the label instead of the number, e.g. 'Error paper, sec:gain': {found}"


def test_every_cited_label_exists(sources: dict[str, str]) -> None:
    labels = {
        folder: set(
            re.findall(r"\\label\{([^}]+)\}", (ROOT / "LatexPDFs" / folder / f"{folder}.tex").read_text())
        )
        for folder in PAPERS.values()
    }
    found = [(f, folder, label) for f, text in sources.items() for folder, label in cited(text)]
    assert len(found) >= 20, "the pattern no longer finds the citations"
    missing = [c for c in found if c[2] not in labels[c[1]]]
    assert not missing, f"labels that are not in the paper's .tex: {missing}"
