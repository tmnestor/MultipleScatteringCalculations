#!/usr/bin/env python3
"""Assemble the data deposit of a paper: what a reader needs to reproduce its tables and figures, and no more.

The paper is the manifest. The script reads what the paper and its supplement cite, adds what those files load,
and copies the result, so a deposit can drift from its paper only if the paper's own citations are wrong; a citation
that names no file stops the build. Design: docs/2026-10-10-reproduction-repository-design.md. What each deposit is
called, the quick checks it offers and the folders it takes are in scripts/paper_repo/releases.yml.

A deposit keeps the layout of the research repository (``cubic_scattering/``, ``scripts/``, ``Mathematica/``,
``LatexPDFs/``), so every relative path in the scripts keeps working. It holds

  * the files the paper cites and, transitively, the local modules, data files and notebooks they load;
  * the package ``cubic_scattering`` with its tests, less the tests that need a file outside the deposit;
  * the sources and data of the paper's figures;
  * a README with one row per cited script, a script of quick checks, an environment file, the licence and the
    SHA-256 of every file.

It does not hold the manuscript. A paper is published by its journal, under the journal's licence, not by a deposit
under this one.

Usage (from the repository root):
    python scripts/assemble_paper_repo.py error <dest> [--force] [--zip] [--allow-dirty]
    python scripts/assemble_paper_repo.py all <folder> ...        one deposit for each paper, in the folder
"""

import argparse
import ast
import fnmatch
import functools
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn

import yaml

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "scripts" / "paper_repo"
CONFIG = TEMPLATES / "releases.yml"

#: Folders whose files a deposit may take because something it holds loads them.
LOADABLE = ("scripts/", "Mathematica/", "scratch/", "LatexPDFs/shared/")
DATA_SUFFIXES = (
    ".json",
    ".jsonl",
    ".npz",
    ".npy",
    ".pkl",
    ".txt",
    ".csv",
    ".dat",
    ".yml",
    ".m",
    ".wl",
    ".tex",
)
FILE_SUFFIXES = (*DATA_SUFFIXES, ".py", ".nb", ".pdf")
WOLFRAM = (".wl", ".m", ".wls")
MANUSCRIPT_SUFFIXES = {".bib", ".aux", ".log", ".bbl", ".blg", ".out", ".gz", ".spl"}

CONFIG_EXAMPLE = """\
releases:
  error:
    name: polynomial-voxel-error            # the folder and the zip file
    title: The Error of Polynomial Voxels for Elastic Waves
    paper: LatexPDFs/PolynomialVoxelError   # the paper's folder
    sources: [PolynomialVoxelError.tex, Supplement.tex]
    result_list: Supplement, Section S19    # where the paper says which script produces which result
    paper_files: [figures, macros.tex]      # what the figures need from the paper's folder
    also: []                                # files the paper does not cite and the deposit needs
    quick:                                  # commands of reproduce.sh, each running a script of the deposit
      - scripts/crosscheck_first_moment_voxel.py
    notebooks:                              # one line for each notebook the paper cites
      ContinuumLimit_Chain.wl: The discrete layer as a chain of planes, and its order of convergence"""


class ReleaseError(ValueError):
    """A fault that stops a build: what is wrong, where, what it should look like, how to fix it."""


def fail(what: str, where: str, should: str, fix: str) -> NoReturn:
    """Raise a ReleaseError that carries all four parts of a diagnosis."""
    raise ReleaseError(
        f"{what}\n  What: {what}\n  Where: {where}\n  Should look like: {should}\n  Fix: {fix}"
    )


# --- configuration -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Release:
    """One deposit, as releases.yml declares it."""

    key: str
    name: str
    title: str
    paper: str
    sources: tuple[str, ...]
    result_list: str
    paper_files: tuple[str, ...]
    also: tuple[str, ...]
    quick: tuple[str, ...]
    notebooks: dict[str, str]


def load_releases(path: Path = CONFIG) -> dict[str, Release]:
    """Read and validate the deposits; every key is required."""
    data = yaml.safe_load(path.read_text()) if path.exists() else None
    if not isinstance(data, dict) or not isinstance(data.get("releases"), dict):
        fail(
            "the list of releases is missing",
            f"{path}, key releases",
            CONFIG_EXAMPLE,
            "add the block above to the file",
        )
    kinds = {
        n: list if t == tuple[str, ...] else dict if t == dict[str, str] else str
        for n, t in Release.__annotations__.items()
        if n != "key"
    }
    out = {}
    for key, raw in data["releases"].items():
        where = f"{path}, key releases.{key}"
        wrong = [n for n, k in kinds.items() if not isinstance((raw or {}).get(n), k)]
        extra = sorted(set(raw or {}) - set(kinds))
        if wrong or extra:
            fail(
                f"release {key!r}: missing or of the wrong type: {wrong}; unknown: {extra}",
                where,
                CONFIG_EXAMPLE,
                "give every key of the example, an empty list as []",
            )
        out[key] = Release(key, **{n: tuple(v) if isinstance(v, list) else v for n, v in raw.items()})
    return out


# --- what the paper cites -----------------------------------------------------------------------------


@functools.cache
def tracked_files() -> tuple[str, ...]:
    """Every file under version control: nothing else may enter a deposit."""
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return tuple(line for line in out.split("\n") if line)


@dataclass
class Citations:
    """The files a paper cites, those cited and left out, and the citations that name no file."""

    files: set[str] = field(default_factory=set)
    left_out: set[str] = field(default_factory=set)
    unresolved: list[str] = field(default_factory=list)


FAMILY = re.compile(r"\\path\{([^}]*_)X(\.\w+)\},\s+for X in\s+(.*?)(?:;|, and their|\s*\(|\. )", re.S)
TOKEN = re.compile(r"\\(?:path|nb|texttt)\{([^{}]*)\}")


def cited_names(tex: str) -> list[tuple[int, str]]:
    """(line, name) of every file name in a TeX source; ``ContinuumLimit_X.wl, for X in A and B`` is expanded."""
    tex = re.sub(r"(?<!\\)%.*", "", tex).replace("\\_", "_")
    names = []

    def expand(m: re.Match[str]) -> str:
        line = tex.count("\n", 0, m.start()) + 1
        names.extend((line, f"{m[1]}{x}{m[2]}") for x in re.split(r",\s*|\s+and\s+|\s+", m[3].strip()) if x)
        return "\n" * m[0].count("\n")

    rest = FAMILY.sub(expand, tex)
    for m in TOKEN.finditer(rest):
        words = m[1].split()
        if (
            words
            and ("/" in words[0] or words[0].endswith(FILE_SUFFIXES))
            and not words[0].startswith((".", "-"))
        ):
            names.append((rest.count("\n", 0, m.start()) + 1, words[0].rstrip("/")))
    return names


def resolve(name: str, paper: str, tracked: Iterable[str]) -> list[str]:
    """The tracked files a cited name stands for: a file, a pattern, or everything in a folder."""
    tracked = list(tracked)
    for base in ("", "Mathematica/", "scripts/", "cubic_scattering/", f"{paper}/", f"{paper}/data/"):
        full = base + name
        hits = [t for t in tracked if t == full or t.startswith(full + "/") or fnmatch.fnmatchcase(t, full)]
        if hits:
            return hits
    return []


def citations(release: Release) -> Citations:
    """What the sources of a paper cite, sorted into taken, left out and unresolved."""
    found = Citations()
    own = tuple(f"{release.paper}/{p}" for p in release.paper_files)
    for source in release.sources:
        for line, name in cited_names((ROOT / release.paper / source).read_text()):
            hits = resolve(name, release.paper, tracked_files())
            if not hits:
                found.unresolved.append(f"{release.paper}/{source}:{line}: {name}")
            elif hits[0].startswith("LatexPDFs/") and not hits[0].startswith(own):
                found.left_out.add(name)
            elif not (name.startswith("cubic_scattering/") and hits != [name]):
                # the package is taken whole, so a citation of one of its folders adds nothing
                found.files.update(hits)
    return found


# --- what those files load ----------------------------------------------------------------------------


def python_loads(text: str) -> tuple[set[str], set[str]]:
    """(modules imported, file-name patterns) of a Python source.

    Docstrings are not read, as they name files for the reader. A formatted name such as ``f"data_p{p}.json"``
    becomes the pattern ``data_p*.json``.
    """
    tree = ast.parse(text)
    modules: set[str] = set()
    prose: set[int] = set()
    patterns: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.name.split(".")[-1] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[-1])
            modules.update(a.name for a in node.names if a.name != "*")
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            prose.add(id(node.value))
        elif isinstance(node, ast.JoinedStr):
            prose.update(id(v) for v in node.values)
            patterns.add("".join(v.value if isinstance(v, ast.Constant) else "*" for v in node.values))  # type: ignore[misc]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
            patterns.add(node.value)
    names = {p.rstrip("/").split("/")[-1] for p in patterns if "\n" not in p and " " not in p}
    # a pattern such as "*.json" would take every record there is
    return modules, {n for n in names if n.endswith((*DATA_SUFFIXES, ".py")) and len(n.split("*")[0]) >= 4}


def quoted_names(text: str) -> set[str]:
    """The file names in the string literals of a Wolfram source, comments left out."""
    text = re.sub(r"\(\*.*?\*\)", "", text, flags=re.S)
    return {s.split("/")[-1] for s in re.findall(r'"([^"\n]+)"', text) if s.endswith(DATA_SUFFIXES)}


def exported_names(text: str) -> set[str]:
    """The files that a Wolfram source exports under a name written out in the call."""
    return {s.split("/")[-1] for s in re.findall(r'Export\[[^;"]*"([^"\n]+)"', text)}


class Index:
    """The files under version control that a deposit may take, arranged for looking up by name."""

    def __init__(self, tracked: Iterable[str]) -> None:
        self.tracked = tuple(tracked)
        self.by_name: dict[str, set[str]] = defaultdict(set)
        self.by_stem: dict[str, set[str]] = defaultdict(set)
        for t in self.tracked:
            if t.startswith(LOADABLE):
                self.by_name[Path(t).name].add(t)
                self.by_stem[str(Path(t).with_suffix(""))].add(t)

    def matching(self, patterns: Iterable[str]) -> set[str]:
        """The files whose name is one of the names or fits one of the patterns."""
        out: set[str] = set()
        for p in patterns:
            names = fnmatch.filter(self.by_name, p) if "*" in p else [p] if p in self.by_name else []
            out.update(*(self.by_name[n] for n in names))
        return out

    @functools.cached_property
    def written_by(self) -> dict[str, set[str]]:
        """For each file that a notebook of the repository exports, the notebooks that do."""
        out: dict[str, set[str]] = defaultdict(set)
        for t in self.tracked:
            if t.startswith("Mathematica/") and t.endswith(".wl"):
                for name in exported_names((ROOT / t).read_text(errors="replace")):
                    out[name].add(t)
        return out


@functools.cache
def index_of(tracked: tuple[str, ...]) -> Index:
    """The index of a list of files, made once."""
    return Index(tracked)


@functools.cache
def loads(path: str, tracked: tuple[str, ...]) -> frozenset[str]:
    """The tracked files that one file loads or writes."""
    index = index_of(tracked)
    found = set(index.by_stem.get(str(Path(path).with_suffix("")), ()))
    if path.startswith("Mathematica/") and not path.endswith(WOLFRAM):
        # a saved output brings the notebook that writes it
        found = set(index.written_by.get(Path(path).name, ()))
    elif path.endswith((".py", ".yml", *WOLFRAM)):
        text = (ROOT / path).read_text(errors="replace")
        if path.endswith(".py"):
            modules, patterns = python_loads(text)
            found |= {t for t in index.matching(f"{m}.py" for m in modules) if t.startswith("scripts/")}
            found |= index.matching(patterns)
        elif path.endswith(WOLFRAM):
            found |= {t for t in index.matching(quoted_names(text)) if t.startswith("Mathematica/")}
        else:
            lines = "\n".join(line.split("#")[0] for line in text.splitlines())
            words = {re.sub(r"\{[^}]*\}", "*", s) for s in re.findall(r"[\w./{}*-]+", lines)}
            words = {s for s in words if s.endswith(FILE_SUFFIXES)}
            found |= index.matching(s.split("/")[-1] for s in words)
            # a registry names its files by their full path, which may lie outside the folders above
            found |= {t for s in words if "/" in s for t in fnmatch.filter(tracked, s)}
    else:
        return frozenset()
    return frozenset(t for t in found if not t.endswith(".nb") and t != path)


def closure(start: Iterable[str]) -> set[str]:
    """The files of ``start`` and everything they load, followed to the end."""
    have = set(start)
    queue = sorted(have)
    while queue:
        for t in sorted(loads(queue.pop(), tracked_files()) - have):
            have.add(t)
            queue.append(t)
    return have


# --- the contents of a deposit -------------------------------------------------------------------------


@dataclass
class Contents:
    """The files of a deposit, and the tests of the package it leaves out with what each would need."""

    files: set[str]
    cited: Citations
    tests_left_out: dict[str, str]


def tests_needing_more(tests: Iterable[str], files: set[str]) -> dict[str, str]:
    """The tests that need a tracked file outside the deposit: test, first such file."""
    out = {}
    index = index_of(tracked_files())
    for test in tests:
        text = (ROOT / test).read_text()
        modules, patterns = python_loads(text)
        named = set(re.findall(r"scripts[./]([A-Za-z_]\w+)", re.sub(r'"""[\s\S]*?"""', "", text)))
        need = {t for t in index.matching(f"{m}.py" for m in modules | named) if t.startswith("scripts/")}
        need |= index.matching(patterns)
        if re.search(r'"(LatexPDFs|aws|docs|comparison/specfem)"', text):
            need.add("the manuscripts or folders outside this deposit")
        if missing := sorted(need - files):
            out[test] = missing[0]
    return out


def contents(release: Release) -> Contents:
    """Everything that goes into a deposit; stops on a citation that names no file."""
    cited = citations(release)
    if cited.unresolved:
        fail(
            f"{len(cited.unresolved)} citations of the paper name no file of the repository",
            "\n    ".join(cited.unresolved),
            r"\path{scripts/measure_layer_bases.py}, a file under version control",
            "correct the name in the paper, or commit the file",
        )
    tracked = tracked_files()
    package = [t for t in tracked if t.startswith("cubic_scattering/")]
    figures = [
        t
        for t in tracked
        if any(
            t == f"{release.paper}/{p}" or t.startswith(f"{release.paper}/{p}/")
            for p in release.paper_files
        )
    ]
    for name in release.also:
        if name not in tracked:
            fail(
                f"release {release.key!r} asks for a file that is not under version control: {name}",
                f"{CONFIG}, key releases.{release.key}.also",
                "also: [conftest.py, pytest.ini]",
                "correct or remove the entry",
            )
    tests = {t for t in package if Path(t).name.startswith("test_") and t.endswith(".py")}
    # a test cited by name brings what it loads; any other is taken only if the deposit has what it needs
    cited_notebooks = {Path(t).name for t in cited.files if t.endswith(".wl")}
    if cited_notebooks != set(release.notebooks):
        fail(
            f"release {release.key!r}: notebooks the paper cites and the list does not describe: "
            f"{sorted(cited_notebooks - set(release.notebooks))}; described and not cited: "
            f"{sorted(set(release.notebooks) - cited_notebooks)}",
            f"{CONFIG}, key releases.{release.key}.notebooks",
            "ContinuumLimit_Chain.wl: The discrete layer as a chain of planes, and its order of convergence",
            "give each notebook the paper cites one line, and remove the others",
        )
    files = closure({*cited.files, *figures, *release.also, *package} - (tests - cited.files))
    left_out = tests_needing_more(sorted(tests), files)
    files |= tests - set(left_out)
    return Contents(files, cited, left_out)


def wolfram_files() -> list[str]:
    """The Wolfram files of ``Mathematica/`` that the deposits hold, for the configuration of the notebooks."""
    held = set().union(*(contents(r).files for r in load_releases().values()))
    return sorted(Path(t).name for t in held if t.startswith("Mathematica/") and t.endswith(WOLFRAM))


# --- the scrub ----------------------------------------------------------------------------------------


def local_exclusions() -> tuple[set[str], list[str]]:
    """Names and text stems of local tooling, from the machine's global git excludes file.

    Nothing machine-local may reach a deposit. The names are read from that file rather than written here, so the
    rule of a deposit and the rule of the machine cannot drift.

    Returns:
        (names, stems): file or directory names that must not be copied, and lower-case word stems that
        must not appear in any text file. A stem is taken from a pattern part that is marked as tooling
        (a leading dot, a wildcard or an upper-case name); plain words such as ``docs`` are not stems.
    """
    out = subprocess.run(["git", "config", "--get", "core.excludesFile"], capture_output=True, text=True)
    raw = out.stdout.strip()
    path = Path(raw).expanduser() if raw else None
    if path is None or not path.exists():
        fail(
            "the machine's global git excludes file is not configured or does not exist",
            f"git config core.excludesFile (currently {raw!r})",
            "core.excludesFile = ~/.gitignore_global, a file listing the local tooling, one pattern per line",
            "git config --global core.excludesFile ~/.gitignore_global, and create the file",
        )
    names: set[str] = set()
    stems: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [q for q in line.strip("/").split("/") if q and q != "**"]
        names.add(parts[-1].replace("*", ""))
        for part in parts:
            marked = part.startswith(".") or "*" in part or part.isupper() or part.split(".")[0].isupper()
            stem = part.replace("*", "").lstrip(".").split(".")[0].lower()
            if marked and stem.isalpha() and len(stem) >= 4 and stem not in stems:
                stems.append(stem)
    return names, stems


def scrub(dest: Path) -> list[str]:
    """Every violation of the rules of a deposit found in ``dest``."""
    names, stems = local_exclusions()
    names |= {"docs", "memory", "plans"}
    # the parent of the home directory, so any absolute path into a user account is caught on any platform; the home
    # itself where that parent is the root (/root in a container), which would forbid every "//" and miss the home
    home = Path.home()
    accounts = home if home.parent == Path(home.anchor) else home.parent
    forbidden = re.compile("|".join(map(re.escape, [f"{accounts}/", *stems])), re.IGNORECASE)
    problems: list[str] = []
    for path in sorted(p for p in dest.rglob("*") if p.is_file()):
        rel = path.relative_to(dest)
        if names.intersection(rel.parts):
            problems.append(f"forbidden name: {rel}")
            continue
        if rel.parts[0] == "LatexPDFs" and (
            path.suffix in MANUSCRIPT_SUFFIXES or path.name.startswith("Supplement")
        ):
            problems.append(f"part of a manuscript: {rel}")
        raw = path.read_bytes()
        if b"\0" in raw[:8192] or path.suffix in {".pdf", ".pkl", ".npz", ".npy"}:
            continue
        for i, line in enumerate(raw.decode(errors="replace").splitlines(), 1):
            if m := forbidden.search(line):
                problems.append(f"{rel}:{i}: '{m[0]}'")
    return problems


# --- the deposit's own files --------------------------------------------------------------------------


def run_lines(path: Path) -> list[str]:
    """The command lines that a script's docstring gives under ``Run`` or ``Usage``."""
    doc = ast.get_docstring(ast.parse(path.read_text())) or ""
    out = []
    for line in doc.splitlines():
        if m := re.search(rf"python (?:-u )?(scripts/{re.escape(path.name)}[^#()]*)", line):
            out.append("python " + re.split(r"\s{3,}|\s\s\(", m[1])[0].rstrip(" ,;`"))
    return out or [f"python scripts/{path.name}"]


def purpose(path: Path) -> str:
    """The first sentence of a script's docstring."""
    first = re.split(r"\n\s*\n", ast.get_docstring(ast.parse(path.read_text())) or "")[0]
    first = re.split(r"(?<=[a-z)\]])\.\s", " ".join(first.split()))[0].rstrip(".")
    return first if len(first) <= 200 else first[:197].rsplit(" ", 1)[0] + " ..."


def table(release: Release, inside: Contents) -> str:
    """One row for each script and notebook the paper cites: what it does, how to run it, its stored results."""
    rows = ["| Script | What it does | Run | Stored results |", "|---|---|---|---|"]
    for name in sorted(inside.cited.files):
        if not name.endswith((".py", ".wl")) or name.startswith("cubic_scattering/"):
            continue
        path = ROOT / name
        run = f"wolframscript -file {name}" if name.endswith(".wl") else run_lines(path)[0]
        stored = sorted(
            t
            for t in loads(name, tracked_files()) & inside.files
            if t.endswith((".json", ".jsonl", ".npz", ".txt"))
            and (Path(t).stem.startswith(path.stem) or Path(t).name in exported_names(path.read_text()))
        )
        what = release.notebooks[path.name] if name.endswith(".wl") else purpose(path)
        what, run = what.replace("|", "\\|"), run.replace("|", "\\|")
        rows.append(f"| `{name}` | {what} | `{run}` | {', '.join(f'`{Path(t).name}`' for t in stored)} |")
    return "\n".join(rows)


def commit() -> str:
    """The commit a deposit is made from."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def own_files(release: Release, inside: Contents) -> dict[str, str]:
    """The files written for a deposit: name, text."""
    missing = "\n".join(
        f"- `{Path(t).name}`, which needs {need}" for t, need in inside.tests_left_out.items()
    )
    fill = {
        "TITLE": release.title,
        "NAME": release.name,
        "COMMIT": commit(),
        "RESULT_LIST": release.result_list,
        "TABLE": table(release, inside),
        "TESTS_LEFT_OUT": missing or "None.",
        "QUICK": "\n".join(f"run {c}" for c in release.quick),
    }
    out = {}
    for name in ("README.md", "reproduce.sh", "environment.yml"):
        text = (TEMPLATES / name).read_text()
        for key, value in fill.items():
            text = text.replace(f"@{key}@", value)
        out[name] = text
    return out


def checksums(dest: Path) -> str:
    """The SHA-256 of every file of a deposit, in the form ``shasum -a 256 -c`` reads."""
    files = sorted(p for p in dest.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest)}\n" for p in files)


def assemble(release: Release, dest: Path) -> Contents:
    """Write the deposit of one paper into the empty folder ``dest``."""
    inside = contents(release)
    for name in release.quick:
        if name.split()[0] not in inside.files:
            fail(
                f"a quick check runs a script that the deposit does not hold: {name}",
                f"{CONFIG}, key releases.{release.key}.quick",
                "quick: [scripts/crosscheck_first_moment_voxel.py]",
                "remove the line, or cite the script in the paper",
            )
    for name in sorted(inside.files):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    for name, text in own_files(release, inside).items():
        (dest / name).write_text(text)
    (dest / "reproduce.sh").chmod(0o755)
    (dest / "MANIFEST.sha256").write_text(checksums(dest))
    return inside


def pack(dest: Path) -> Path:
    """The deposit as one zip file beside its folder, the same bytes for the same contents."""
    target = dest.with_name(dest.name + ".zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(p for p in dest.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(f"{dest.name}/{path.relative_to(dest)}", date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = (0o755 if path.suffix == ".sh" else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
    return target


def build(release: Release, dest: Path, force: bool, make_zip: bool) -> bool:
    """Build one deposit and report on it; False if it fails the scrub."""
    if dest.exists() and any(dest.iterdir()):
        if not force:
            fail(
                f"{dest} is not empty", str(dest), "an empty or absent folder", "pass --force to replace it"
            )
        if not (dest / "MANIFEST.sha256").exists():
            fail(
                f"{dest} is not a deposit made by this script, so --force will not empty it",
                str(dest),
                "a folder with a MANIFEST.sha256",
                "name another folder",
            )
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    inside = assemble(release, dest)
    files = [p for p in dest.rglob("*") if p.is_file()]
    print(f"{release.name}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")
    for p in sorted(files, key=lambda p: -p.stat().st_size):
        if p.stat().st_size > 5e6:
            print(f"  over 5 MB: {p.relative_to(dest)} ({p.stat().st_size / 1e6:.1f} MB)")
    print(f"  cited and left out (manuscripts): {', '.join(sorted(inside.cited.left_out)) or 'none'}")
    print(f"  tests of the package left out: {len(inside.tests_left_out)}")
    if problems := scrub(dest):
        print("  the deposit fails the scrub; correct these in the repository and build again:")
        print("\n".join(f"    {p}" for p in problems))
        return False
    if make_zip:
        archive = pack(dest)
        print(f"  {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    return True


def main(argv: list[str] | None = None) -> int:
    """Build the deposits named on the command line."""
    releases = load_releases()
    ap = argparse.ArgumentParser(description="Assemble the data deposit of a paper.")
    ap.add_argument("paper", choices=[*releases, "all"])
    ap.add_argument("dest", type=Path)
    ap.add_argument("--force", action="store_true", help="replace a deposit that is there")
    ap.add_argument("--zip", action="store_true", help="also write the deposit as one zip file")
    ap.add_argument("--allow-dirty", action="store_true", help="build from files that are not committed")
    args = ap.parse_args(argv)
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    if changed and not args.allow_dirty:
        print("tracked files are changed and not committed, so no commit describes the deposit:")
        print(changed + "commit them, or pass --allow-dirty for a trial")
        return 2
    try:
        if args.paper != "all":
            return 0 if build(releases[args.paper], args.dest.resolve(), args.force, args.zip) else 1
        good = [build(r, args.dest.resolve() / r.name, args.force, args.zip) for r in releases.values()]
        return 0 if all(good) else 1
    except ReleaseError as err:
        print(err)
        return 1


if __name__ == "__main__":
    sys.exit(main())
