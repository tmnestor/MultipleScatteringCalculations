"""The builder of the papers' data deposits: what it reads out of a paper, what it adds, and what it refuses."""

import ast
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import assemble_paper_repo as apr  # noqa: E402

RELEASES = apr.load_releases()


@pytest.fixture(scope="module")
def inside() -> dict[str, apr.Contents]:
    """The contents of every deposit."""
    return {key: apr.contents(r) for key, r in RELEASES.items()}


def assert_diagnostic(err: pytest.ExceptionInfo[apr.ReleaseError]) -> None:
    """The message says what is wrong, where, what it should look like and how to fix it."""
    assert all(part in str(err.value) for part in ("What:", "Where:", "Should look like:", "Fix:"))


# --- reading a paper -----------------------------------------------------------------------------------


def test_cited_names_takes_files_and_expands_a_family() -> None:
    tex = "\n".join(
        [
            r"% \path{scripts/commented_out.py}",
            r"\path{scripts/a.py --weak} and \nb{Continuum\_B.wl}, with \texttt{blocks} and \texttt{.json}",
            r"\path{Mathematica/N_X.wl}, for X in One, Two and Three (data), and \path{scripts/data/}.",
        ]
    )
    names = apr.cited_names(tex)
    assert (2, "scripts/a.py") in names and (2, "Continuum_B.wl") in names
    assert {n for _, n in names if n.startswith("Mathematica")} == {
        "Mathematica/N_One.wl",
        "Mathematica/N_Two.wl",
        "Mathematica/N_Three.wl",
    }
    assert (3, "scripts/data") in names
    assert not {"scripts/commented_out.py", "blocks", ".json"} & {n for _, n in names}


def test_resolve_finds_files_patterns_and_folders() -> None:
    tracked = [
        "scripts/a_1.py",
        "scripts/a_2.py",
        "Mathematica/B.wl",
        "scratch/run/x.txt",
        "scratch/run2/y.txt",
    ]
    assert apr.resolve("B.wl", "P", tracked) == ["Mathematica/B.wl"]
    assert apr.resolve("scripts/a_*.py", "P", tracked) == tracked[:2]
    assert apr.resolve("scratch/run", "P", tracked) == ["scratch/run/x.txt"]
    assert apr.resolve("scripts/none.py", "P", tracked) == []


def test_a_citation_that_names_no_file_stops_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "p.tex").write_text("text\n\\path{scripts/not_there.py}\n")
    monkeypatch.setattr(apr, "ROOT", tmp_path)
    monkeypatch.setattr(apr, "tracked_files", lambda: ("scripts/there.py",))
    release = apr.Release("k", "n", "t", "paper", ("p.tex",), "r", (), (), (), {})
    with pytest.raises(apr.ReleaseError, match="paper/p.tex:2: scripts/not_there.py") as err:
        apr.contents(release)
    assert_diagnostic(err)


# --- what a file loads ---------------------------------------------------------------------------------


def test_python_loads_reads_imports_and_names_but_not_prose() -> None:
    modules, names = apr.python_loads(
        '"""Compare with ``docstring_only.json``."""\n'
        "import helper\nfrom scripts.other import f\nfrom third import *\n"
        'A = ROOT / "data" / "table.json"\nB = f"runs/data_p{p}_k{k:g}.npz"\nC = f"{tag}.json"\n'
    )
    assert modules == {"helper", "other", "f", "third"}
    assert names == {"table.json", "data_p*_k*.npz"}


def test_quoted_names_leaves_comments_out() -> None:
    assert apr.quoted_names('(* see "old.json" *) Get["Lib.wl"]; Export["out.json", x]; "plain"') == {
        "Lib.wl",
        "out.json",
    }


def test_a_saved_output_brings_the_notebook_that_writes_it() -> None:
    assert apr.exported_names('x = Import["in.json"]; Export[base <> "out.json", x]') == {"out.json"}
    assert "Mathematica/ContinuumLimit_ObliqueExport.wl" in apr.loads(
        "Mathematica/ContinuumLimit_oblique_ref.json", apr.tracked_files()
    )


# --- configuration -------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", [{"quick": None}, {"unknown": 1}])
def test_a_faulty_configuration_is_refused(tmp_path: Path, change: dict) -> None:
    data = yaml.safe_load(apr.CONFIG.read_text())
    data["releases"]["error"].update(change)
    (tmp_path / "r.yml").write_text(yaml.safe_dump(data))
    with pytest.raises(apr.ReleaseError) as err:
        apr.load_releases(tmp_path / "r.yml")
    assert_diagnostic(err)


# --- the two deposits ---------------------------------------------------------------------------------


@pytest.mark.parametrize("key", RELEASES)
def test_every_import_of_a_deposit_is_in_it_or_in_its_environment(
    key: str, inside: dict[str, apr.Contents]
) -> None:
    env = yaml.safe_load((apr.TEMPLATES / "environment.yml").read_text().replace("@NAME@", "x"))[
        "dependencies"
    ]
    have = {d.split("=")[0].replace("-", "_") for d in env} | set(sys.stdlib_module_names)
    have |= {"cubic_scattering", "scripts", "yaml", "torch"}
    files = inside[key].files
    have |= {Path(f).stem for f in files}
    # modules of the thesis code and of a second repository, kept elsewhere: a test that needs them is skipped without
    # them, and no script that a paper cites imports them
    private = {"GlobalMatrix", "Kennett_Reflectivity", "layer_model", "scattering_matrices"}
    missing = {}
    for f in files:
        if f.endswith(".py"):
            tree = ast.parse((ROOT / f).read_text())
            names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            names |= {
                n.module
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and n.module and not n.level
            }
            if lost := {n.split(".")[0] for n in names} - have - private:
                missing[f] = lost
    assert not missing


@pytest.mark.parametrize("key", RELEASES)
def test_a_deposit_holds_what_the_paper_cites_and_no_manuscript(
    key: str, inside: dict[str, apr.Contents]
) -> None:
    c = inside[key]
    assert c.cited.files <= c.files and len(c.cited.files) > 30
    folder = RELEASES[key].paper
    assert not [
        f
        for f in c.files
        if f.startswith(folder) and f.endswith((".bib", "Supplement.tex", "Supplement.pdf"))
    ]
    assert not {f"{folder}/{s}" for s in RELEASES[key].sources} & c.files
    assert c.files <= set(apr.tracked_files())


@pytest.mark.parametrize("key", RELEASES)
def test_a_registry_brings_every_record_it_names(key: str, inside: dict[str, apr.Contents]) -> None:
    """The orders of convergence are computed from the records of both papers."""
    files = inside[key].files
    assert "scripts/convergence_orders.yml" in files
    assert "LatexPDFs/PolynomialVoxelError/figures/data_graded_sphere_ka0.5.json" in files
    assert "scripts/measure_two_term_fft_ka2_core0.75_p1.json" in files


@pytest.mark.parametrize("key", RELEASES)
def test_the_quick_checks_are_scripts_of_the_deposit(key: str, inside: dict[str, apr.Contents]) -> None:
    quick = RELEASES[key].quick
    assert len(quick) >= 5
    assert {q.split()[0] for q in quick} <= inside[key].files


@pytest.mark.parametrize("key", RELEASES)
def test_the_readme_has_a_row_for_every_script_cited(key: str, inside: dict[str, apr.Contents]) -> None:
    own = apr.own_files(RELEASES[key], inside[key])
    scripts = [f for f in inside[key].cited.files if f.startswith("scripts/") and f.endswith(".py")]
    rows = [line for line in own["README.md"].splitlines() if line.startswith("| `")]
    assert scripts and all(any(row.startswith(f"| `{s}` |") for row in rows) for s in scripts)
    assert not [name for name, text in own.items() if "@" in text.replace("$@", "")], (
        "a placeholder is not filled"
    )


# --- the checks on a built deposit --------------------------------------------------------------------


def test_the_scrub_refuses_home_paths_and_manuscripts(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "good.py").write_text("x = 1\n")
    assert apr.scrub(tmp_path) == []
    (tmp_path / "scripts" / "bad.py").write_text(f"P = '{Path.home()}/x'\n")
    (tmp_path / "LatexPDFs").mkdir()
    (tmp_path / "LatexPDFs" / "refs.bib").write_text("")
    problems = apr.scrub(tmp_path)
    assert len(problems) == 2 and "refs.bib" in problems[0] and "bad.py:1" in problems[1]


def test_force_does_not_empty_a_folder_it_did_not_make(tmp_path: Path) -> None:
    (tmp_path / "mine.txt").write_text("keep")
    with pytest.raises(apr.ReleaseError) as err:
        apr.build(RELEASES["error"], tmp_path, force=True, make_zip=False)
    assert_diagnostic(err)
    assert (tmp_path / "mine.txt").read_text() == "keep"


def test_the_same_deposit_packs_to_the_same_bytes(tmp_path: Path) -> None:
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "a.txt").write_text("1")
    (folder / "MANIFEST.sha256").write_text(apr.checksums(folder))
    first = apr.pack(folder).read_bytes()
    (folder / "a.txt").touch()
    assert apr.pack(folder).read_bytes() == first
