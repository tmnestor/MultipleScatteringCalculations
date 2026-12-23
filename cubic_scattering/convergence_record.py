"""The record of every order of convergence the papers quote, computed from stored errors.

The registry ``scripts/convergence_orders.yml`` names each error sequence: the data file that holds it, where
in that file the refinements and the errors are, and which orders are wanted from it. This module reads the
registry, computes the orders with :mod:`cubic_scattering.convergence`, and renders two things:

* a record (a dictionary, written as JSON beside the script that calls this), holding for each sequence the
  refinements, the errors, the apparent order between each grid and the next and between each named pair,
  the least-squares order with its standard error, and the digest of the data file it was read from;
* a TeX file of definitions, from which a paper takes a number by its key:

  ``\\ord{sequence:4-16}``      the apparent order between grids 4 and 16;
  ``\\ord{sequence:finest}``    that between the two finest grids whose error is above the sequence's floor;
  ``\\ord{sequence:fit}``       the least-squares order, and ``\\ordse{sequence:fit}`` its standard error;
  ``\\ord{sequence:lo:6-24}``   the smallest apparent order between neighbouring grids from 6 to 24, and
  ``\\ord{sequence:hi:6-24}``   the largest;
  ``\\ord{group:lo}``           the smallest of a named group of the orders above, and ``\\ord{group:hi}``.

  An optional argument sets the decimals, ``\\ord[3]{...}``; a key with no record stops the compilation.

No order is typed into a paper: it is computed here from the errors, or the paper does not compile.
"""

import fnmatch
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from cubic_scattering.convergence import apparent_order, least_squares_order, successive_orders

TEXT_KEYS = ("description", "produced_by", "source", "n", "error")
SEQUENCE_KEYS = (*TEXT_KEYS, "pairs", "fit", "spans", "finest_above", "expand")
TOP_KEYS = ("tex_output", "decimals", "record_rtol", "sequences", "groups")

EXAMPLE = """\
tex_output: LatexPDFs/shared/convergence_orders.tex
decimals: [1, 2, 3]
record_rtol: 1.0e-14
sequences:
  layer-{scheme}:
    description: Uniform layer, P at normal incidence, {scheme}, reflection
    produced_by: Mathematica/ContinuumLimit_Figure.wl
    source: Mathematica/ContinuumLimit_figure_data.json
    n: "normal.{scheme}[*][0]"
    error: "normal.{scheme}[*][1]"
    pairs: [[4, 16]]
    fit: [4, 32]
    spans: []
    finest_above: null
    expand: {scheme: {mean: G0, first: G1}}
groups:
  layer-fits: ["layer-*:fit"]
"""


class RegistryError(ValueError):
    """The registry of error sequences is wrong; the message says what, where, the valid form and the fix."""


def _fail(what: str, registry: Path, key: str, fix: str) -> RegistryError:
    """A registry error that says what is wrong, where, what a valid file looks like and how to recover."""
    return RegistryError(
        f"{what}\n  file: {registry.resolve()}\n  key:  {key}\n  a valid registry looks like:\n"
        + "".join(f"    {line}\n" for line in EXAMPLE.splitlines())
        + f"  to fix: {fix}"
    )


_TOKEN = re.compile(r"([^.\[\]]+)|\[(\*)(?:\?([^\]]+))?\]|\[\?([^\]]+)\]|\[(-?\d+)\]")


def _matches(item: Any, condition: str) -> bool:
    """Whether a row satisfies ``key=value&key=value`` (numbers compared as numbers)."""
    for clause in condition.split("&"):
        key, _, wanted = clause.partition("=")
        if not isinstance(item, dict) or key not in item:
            return False
        have = item[key]
        try:
            if float(have) != float(wanted):
                return False
        except (TypeError, ValueError):
            if str(have) != wanted:
                return False
    return True


def resolve(data: Any, path: str) -> Any:
    """Follow a path into parsed JSON.

    The path is a chain of keys joined by full stops, with ``[k]`` for the k-th item of a list, ``[*]`` for
    every item, ``[*?key=value&key=value]`` for every item that is a mapping with those values, and
    ``[?key=value]`` for the one item that has them. After a ``[*]`` the rest of the path is applied to each
    item, so ``rows[*].error`` is the list of every row's error and ``normal.G0[*][1]`` the second entry of
    every pair.

    Args:
        data: The parsed file.
        path: The path.

    Returns:
        The value, or the list of values where the path maps over a list.

    Raises:
        KeyError: A key or index of the path is not in the data; the message names it and what is there.
    """
    position = 0
    steps: list[tuple[str, str | None]] = []
    for found in _TOKEN.finditer(path):
        if path[position : found.start()].strip(".") != "":
            raise KeyError(f"cannot read the path {path!r} at {path[position:]!r}")
        position = found.end()
        if found.group(1) is not None:
            steps.append(("key", found.group(1)))
        elif found.group(2) is not None:
            steps.append(("all", found.group(3)))
        elif found.group(4) is not None:
            steps.append(("one", found.group(4)))
        else:
            steps.append(("index", found.group(5)))
    if position != len(path) or not steps:
        raise KeyError(f"cannot read the path {path!r} at {path[position:]!r}")

    def walk(value: Any, at: int) -> Any:
        if at == len(steps):
            return value
        kind, arg = steps[at]
        if kind == "key":
            if not isinstance(value, dict) or arg not in value:
                have = sorted(value) if isinstance(value, dict) else type(value).__name__
                raise KeyError(f"no key {arg!r} on the path {path!r}; there is {have}")
            return walk(value[arg], at + 1)
        if not isinstance(value, list):
            raise KeyError(f"the path {path!r} expects a list where there is a {type(value).__name__}")
        if kind == "index":
            if not -len(value) <= int(arg or 0) < len(value):
                raise KeyError(f"no item {arg} on the path {path!r}; the list has {len(value)}")
            return walk(value[int(arg or 0)], at + 1)
        chosen = [item for item in value if arg is None or _matches(item, arg)]
        if kind == "one":
            if len(chosen) != 1:
                raise KeyError(
                    f"{len(chosen)} items have {arg!r} on the path {path!r}; exactly one is needed"
                )
            return walk(chosen[0], at + 1)
        return [walk(item, at + 1) for item in chosen]

    return walk(data, 0)


def load_source(path: Path) -> Any:
    """Parse a data file: JSON, or JSON lines (one record a line) as a list of records."""
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _is_number(value: Any) -> bool:
    """Whether a value is a number and not a truth value."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_pair(value: Any) -> bool:
    """Whether a value is two different numbers in increasing order."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(_is_number(v) for v in value)
        and value[0] < value[1]
    )


def _expanded(name: str, entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The sequences one registry entry stands for: one for each combination of its ``expand`` values.

    A placeholder ``{key}`` in the entry's name takes the short name of a value, and in its text fields the
    value itself; where ``expand`` gives a list the two are the same.
    """
    choices = []
    for key, values in entry["expand"].items():
        pairs = values.items() if isinstance(values, dict) else [(v, v) for v in values]
        choices.append([(key, str(short), str(full)) for short, full in pairs])
    out = {}
    for combination in itertools.product(*choices):
        member, fields = name, {key: entry[key] for key in TEXT_KEYS}
        for key, short, full in combination:
            member = member.replace(f"{{{key}}}", short)
            fields = {k: v.replace(f"{{{key}}}", full) for k, v in fields.items()}
        out[member] = {**entry, **fields}
    return out


def load_registry(registry: Path) -> dict[str, Any]:
    """Read and validate the registry, before any data file is opened.

    Args:
        registry: The YAML file.

    Returns:
        The parsed registry, with each entry of ``sequences`` expanded into the sequences it stands for.

    Raises:
        RegistryError: A key is missing, unknown or of the wrong form.
    """
    if not registry.is_file():
        raise _fail(
            "The registry of error sequences is missing.", registry, "(the file)", "create the file"
        )
    config = yaml.safe_load(registry.read_text())
    if not isinstance(config, dict):
        raise _fail(
            "The registry is not a mapping.", registry, "(top level)", "write the five top-level keys"
        )
    for key in TOP_KEYS:
        if key not in config:
            fix = f"add '{key}:' at the top level ('groups: {{}}' asks for none)"
            raise _fail(f"The key '{key}' is missing.", registry, key, fix)
    extra = sorted(set(config) - set(TOP_KEYS))
    if extra:
        raise _fail(f"Unknown keys {extra}; allowed: {list(TOP_KEYS)}.", registry, extra[0], "remove them")
    decimals = config["decimals"]
    if (
        not isinstance(decimals, list)
        or not decimals
        or not all(type(d) is int and 0 <= d <= 6 for d in decimals)
    ):
        what = "'decimals' must be a list of whole numbers from 0 to 6."
        raise _fail(what, registry, "decimals", "e.g. [1, 2, 3]")
    rtol = config["record_rtol"]
    if type(rtol) is not float or not 0.0 <= rtol <= 1e-10:
        what = "'record_rtol' must be a number from 0.0 to 1.0e-10, with a decimal point."
        raise _fail(what, registry, "record_rtol", "write 'record_rtol: 1.0e-14' at the top level")
    if not isinstance(config["sequences"], dict) or not config["sequences"]:
        what = "'sequences' must be a mapping with at least one sequence."
        raise _fail(what, registry, "sequences", "add one")
    sequences: dict[str, dict[str, Any]] = {}
    for name, entry in config["sequences"].items():
        _check_entry(str(name), entry, registry)
        for member, fields in _expanded(str(name), entry).items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", member):
                what = f"The sequence name {member!r} must be letters, digits, hyphens and full stops."
                raise _fail(
                    what, registry, f"sequences.{name}", "rename it, or give every placeholder a value"
                )
            if member in sequences:
                what = f"Two sequences are named {member!r}."
                raise _fail(what, registry, f"sequences.{name}", "put every 'expand' key in the name")
            sequences[member] = fields
    groups = config["groups"]
    if not isinstance(groups, dict):
        raise _fail("'groups' must be a mapping.", registry, "groups", "write 'groups: {}' for none")
    for name, patterns in groups.items():
        where = f"groups.{name}"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", str(name)) or name in sequences:
            what = f"The group name {name!r} must be letters, digits, hyphens and full stops, and not a sequence."
            raise _fail(what, registry, where, "rename it")
        if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) for p in patterns):
            what = "A group must be a list of order keys or patterns, e.g. ['layer-*:fit']."
            raise _fail(what, registry, where, "list the keys of the orders it holds")
    return {**config, "sequences": sequences}


def _check_entry(name: str, entry: Any, registry: Path) -> None:
    """Check one entry of ``sequences``, before it is expanded."""
    where = f"sequences.{name}"
    if not isinstance(entry, dict):
        raise _fail("A sequence must be a mapping.", registry, where, "give it the keys of the example")
    for key in SEQUENCE_KEYS:
        if key not in entry:
            fix = (
                f"add '{key}:' under '{name}:' ('pairs: []', 'fit: null', 'spans: []', 'finest_above: null' and "
                "'expand: {}' ask for nothing)"
            )
            what = f"The key '{key}' is missing (allowed: {list(SEQUENCE_KEYS)})."
            raise _fail(what, registry, f"{where}.{key}", fix)
    extra = sorted(set(entry) - set(SEQUENCE_KEYS))
    if extra:
        what = f"Unknown keys {extra}; allowed: {list(SEQUENCE_KEYS)}."
        raise _fail(what, registry, f"{where}.{extra[0]}", "remove them")
    for key in TEXT_KEYS:
        if not isinstance(entry[key], str) or not entry[key].strip():
            raise _fail(f"'{key}' must be text.", registry, f"{where}.{key}", "see the example")
    for key in ("pairs", "spans"):
        if not isinstance(entry[key], list) or not all(_is_pair(p) for p in entry[key]):
            what = f"'{key}' must be a list of pairs of refinements, e.g. [[4, 16]], or [] for none."
            raise _fail(
                what, registry, f"{where}.{key}", f"write '{key}: []' or a list of [first, last] pairs"
            )
    if entry["fit"] is not None and not _is_pair(entry["fit"]):
        what = "'fit' must be the first and last refinement fitted, e.g. [4, 32], or null for no fit."
        raise _fail(what, registry, f"{where}.fit", "write 'fit: null' or 'fit: [first, last]'")
    floor = entry["finest_above"]
    if floor is not None and not (_is_number(floor) and floor >= 0):
        what = (
            "'finest_above' must be the floor below which a grid's error is not used, e.g. 1.0e-7, or null."
        )
        raise _fail(what, registry, f"{where}.finest_above", "write 'finest_above: null' or a number")
    expand = entry["expand"]
    good = isinstance(expand, dict) and all(
        isinstance(values, list | dict) and values and all(isinstance(v, str | int | float) for v in values)
        for values in expand.values()
    )
    if not good:
        what = (
            "'expand' must map each placeholder to its values, e.g. {scheme: {mean: G0, first: G1}}, or {}."
        )
        raise _fail(what, registry, f"{where}.expand", "write 'expand: {}' for a single sequence")
    for key in expand:
        if f"{{{key}}}" not in name:
            what = f"The placeholder {{{key}}} is not in the sequence name, so its sequences would share a name."
            raise _fail(what, registry, f"{where}.expand.{key}", f"put {{{key}}} in the name")


def _grid_name(n: float) -> str:
    """A refinement as it is written in a key: 16 for 16.0, 0.5 for 0.5."""
    return f"{n:g}"


def _sequence_record(name: str, entry: dict[str, Any], root: Path, registry: Path) -> dict[str, Any]:
    """The orders of one sequence, with the errors they were computed from."""
    where = f"sequences.{name}"
    source = root / entry["source"]
    if not source.is_file():
        fix = "run the script named in 'produced_by', or correct the path"
        raise _fail(f"The data file {source} does not exist.", registry, f"{where}.source", fix)
    data = load_source(source)
    columns = {}
    for key in ("n", "error"):
        try:
            column = resolve(data, entry[key])
        except KeyError as err:
            what = f"{err.args[0]} (in {entry['source']})."
            raise _fail(what, registry, f"{where}.{key}", "correct the path") from None
        if not isinstance(column, list) or not all(_is_number(v) for v in column):
            what = f"The path {entry[key]!r} does not give a list of numbers in {entry['source']}: {str(column)[:80]}"
            fix = "point it at the list, e.g. 'rows[*].error' or 'normal.G0[*][1]'"
            raise _fail(what, registry, f"{where}.{key}", fix)
        columns[key] = [float(v) for v in column]
    if len(columns["n"]) != len(columns["error"]):
        what = f"{len(columns['n'])} refinements but {len(columns['error'])} errors (in {entry['source']})."
        raise _fail(what, registry, where, "correct the paths 'n' and 'error'")
    ordered = sorted(zip(columns["n"], columns["error"], strict=True))
    n, error = [g for g, _ in ordered], [e for _, e in ordered]
    try:
        neighbours = successive_orders(n, error)
    except ValueError as err:
        what = f"{err} (in {entry['source']})."
        raise _fail(what, registry, where, "correct the paths 'n' and 'error'") from None

    def error_at(grid: float, key: str) -> float:
        if grid not in n:
            what = f"There is no grid {grid:g}; the sequence has {[_grid_name(v) for v in n]}."
            raise _fail(what, registry, f"{where}.{key}", "name grids that are in the sequence")
        return error[n.index(grid)]

    record: dict[str, Any] = {
        "description": entry["description"],
        "produced_by": entry["produced_by"],
        "source": entry["source"],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "n": n,
        "error": error,
        "successive": [
            {"from": n[i], "to": n[i + 1], "order": neighbours[i]} for i in range(len(neighbours))
        ],
        "pairs": [
            {"from": a, "to": b, "order": apparent_order(a, error_at(a, "pairs"), b, error_at(b, "pairs"))}
            for a, b in entry["pairs"]
        ],
        "fit": None,
        "spans": [],
        "finest": None,
    }
    if entry["fit"] is not None:
        first, last = entry["fit"]
        error_at(first, "fit"), error_at(last, "fit")
        chosen = [i for i, grid in enumerate(n) if first <= grid <= last]
        fit = least_squares_order([n[i] for i in chosen], [error[i] for i in chosen])
        record["fit"] = {"n": list(fit.n), "order": fit.order, "standard_error": fit.standard_error}
    for first, last in entry["spans"]:
        error_at(first, "spans"), error_at(last, "spans")
        inside = [s["order"] for s in record["successive"] if first <= s["from"] and s["to"] <= last]
        record["spans"].append({"from": first, "to": last, "lowest": min(inside), "highest": max(inside)})
    if entry["finest_above"] is not None:
        floor = entry["finest_above"]
        above = [i for i in range(len(n)) if error[i] > floor]
        if len(above) < 2:
            what = f"Fewer than two grids have an error above {floor:g}."
            raise _fail(what, registry, f"{where}.finest_above", "lower the floor, or write null")
        a, b = above[-2], above[-1]
        order = apparent_order(n[a], error[a], n[b], error[b])
        record["finest"] = {"floor": floor, "from": n[a], "to": n[b], "order": order}
    return record


def order_values(name: str, seq: dict[str, Any]) -> dict[str, float]:
    """Every order of one sequence of the record, by the key a paper names it with."""
    values: dict[str, float] = {}
    for item in seq["successive"] + seq["pairs"]:
        values[f"{name}:{_grid_name(item['from'])}-{_grid_name(item['to'])}"] = item["order"]
    for span in seq["spans"]:
        grids = f"{_grid_name(span['from'])}-{_grid_name(span['to'])}"
        values[f"{name}:lo:{grids}"] = span["lowest"]
        values[f"{name}:hi:{grids}"] = span["highest"]
    if seq["finest"] is not None:
        values[f"{name}:finest"] = seq["finest"]["order"]
    if seq["fit"] is not None:
        values[f"{name}:fit"] = seq["fit"]["order"]
    return values


def build_record(registry: Path, root: Path) -> dict[str, Any]:
    """Compute every order the registry asks for.

    Args:
        registry: The YAML registry of error sequences.
        root: The repository root, against which the registry's paths are read.

    Returns:
        The record: the estimators in words, one entry for each sequence, and one for each group.
    """
    config = load_registry(registry)
    sequences = {
        name: _sequence_record(name, entry, root, registry) for name, entry in config["sequences"].items()
    }
    every = {
        key: value for name, seq in sequences.items() for key, value in order_values(name, seq).items()
    }
    groups = {}
    for name, patterns in config["groups"].items():
        members: dict[str, float] = {}
        for pattern in patterns:
            found = {key: every[key] for key in fnmatch.filter(every, pattern)}
            if not found:
                what = f"No recorded order has the key {pattern!r}."
                raise _fail(
                    what, registry, f"groups.{name}", "name orders that exist, e.g. 'layer-mean:fit'"
                )
            members.update(found)
        groups[name] = {
            "members": members,
            "lowest": min(members.values()),
            "highest": max(members.values()),
        }
    return {
        "estimators": {
            "apparent order": "ln(e_1 / e_2) / ln(n_2 / n_1) between two grids, e the stored error, n the refinement",
            "finest": "the apparent order between the two finest grids whose error is above the stated floor",
            "least-squares order": "minus the slope of ln e against ln n over the grids listed under 'fit'",
            "standard error": "sqrt(RSS / (m - 2) / S_xx) of that slope, for m grids; null for m = 2",
            "group": "the lowest and highest of the listed orders",
        },
        "registry": str(registry.relative_to(root)),
        "sequences": sequences,
        "groups": groups,
    }


def _one_figure(x: float) -> str:
    """A standard error to one significant figure, as TeX: 0.004, or 3\\times10^{-5} below 1e-4."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.0e}".split("e")
    if int(exponent) >= -4:
        return f"{float(f'{x:.0e}'):.{max(-int(exponent), 0)}f}"
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


TEX_HEAD = """\
% Orders of convergence, computed from the stored errors. DO NOT EDIT: written by
% scripts/compute_convergence_orders.py from scripts/convergence_orders.yml; the numbers, with the
% errors they come from, are in scripts/compute_convergence_orders.json.
%   \\ord{sequence:4-16}      apparent order between grids 4 and 16, ln(e_4/e_16)/ln(16/4)
%   \\ord{sequence:finest}    apparent order between the two finest grids above the sequence's floor
%   \\ord{sequence:fit}       least-squares order over the fitted grids; \\ordse{sequence:fit} its standard error
%   \\ord{sequence:lo:6-24}, \\ord{sequence:hi:6-24}   smallest and largest apparent order between
%                            neighbouring grids from 6 to 24
%   \\ord{group:lo}, \\ord{group:hi}   smallest and largest of a named group of the orders above
%   \\ordrange{sequence:6-24}, \\ordrange{group}   the same two as text, for use outside mathematics: one
%                            number where they print alike, otherwise the smallest, 'to', the largest
% An optional argument gives the decimals, \\ord[3]{...}; the default is 2.
\\newcommand{\\ord}[2][2]{\\ifcsname ord@#2@#1\\endcsname\\csname ord@#2@#1\\endcsname\\else
  \\errmessage{No recorded order '#2' to #1 decimals: add it to scripts/convergence_orders.yml and run
  scripts/compute_convergence_orders.py}\\fi}
\\newcommand{\\ordse}[1]{\\ifcsname ordse@#1\\endcsname\\csname ordse@#1\\endcsname\\else
  \\errmessage{No recorded standard error '#1': add a fit of three or more grids to
  scripts/convergence_orders.yml and run scripts/compute_convergence_orders.py}\\fi}
\\newcommand{\\orddef}[3]{\\expandafter\\gdef\\csname ord@#1@#2\\endcsname{#3}}
\\newcommand{\\ordsedef}[2]{\\expandafter\\gdef\\csname ordse@#1\\endcsname{#2}}
\\newcommand{\\ordrange}[2][2]{\\ifcsname ordrange@#2@#1\\endcsname\\csname ordrange@#2@#1\\endcsname\\else
  \\errmessage{No recorded range '#2' to #1 decimals: add a span or a group to
  scripts/convergence_orders.yml and run scripts/compute_convergence_orders.py}\\fi}
\\newcommand{\\ordrangedef}[3]{\\expandafter\\gdef\\csname ordrange@#1@#2\\endcsname{#3}}
"""


def _range_line(key: str, lowest: float, highest: float, decimals: int) -> str:
    """The definition of a range as text: one number where the two ends print alike, else 'a to b'."""
    low, high = f"{lowest:.{decimals}f}", f"{highest:.{decimals}f}"
    text = f"${low}$" if low == high else f"${low}$ to ${high}$"
    return f"\\ordrangedef{{{key}}}{{{decimals}}}{{{text}}}"


def render_tex(record: dict[str, Any], decimals: list[int]) -> str:
    """The TeX definitions of every order in the record.

    Args:
        record: The record of :func:`build_record`.
        decimals: The numbers of decimals to define each order at.

    Returns:
        The text of the TeX file.
    """
    lines = TEX_HEAD.splitlines()
    for name, seq in record["sequences"].items():
        lines.append(f"% {name}: {seq['description']} ({seq['source']})")
        for key, value in order_values(name, seq).items():
            lines.extend(f"\\orddef{{{key}}}{{{d}}}{{{value:.{d}f}}}" for d in decimals)
        for span in seq["spans"]:
            key = f"{name}:{_grid_name(span['from'])}-{_grid_name(span['to'])}"
            lines.extend(_range_line(key, span["lowest"], span["highest"], d) for d in decimals)
        if seq["fit"] is not None and seq["fit"]["standard_error"] is not None:
            lines.append(f"\\ordsedef{{{name}:fit}}{{{_one_figure(seq['fit']['standard_error'])}}}")
    for name, group in record["groups"].items():
        lines.append(f"% group {name}: {len(group['members'])} orders")
        for end, value in (("lo", group["lowest"]), ("hi", group["highest"])):
            lines.extend(f"\\orddef{{{name}:{end}}}{{{d}}}{{{value:.{d}f}}}" for d in decimals)
        lines.extend(_range_line(name, group["lowest"], group["highest"], d) for d in decimals)
    return "\n".join(lines) + "\n"


def render_json(record: dict[str, Any]) -> str:
    """The record as the text of its JSON file."""
    return json.dumps(record, indent=1) + "\n"


def same_record(stored: Any, computed: Any, rtol: float) -> bool:
    """Whether two records agree: floating-point numbers to ``rtol``, everything else exactly.

    The last digit of an order depends on the processor, so the record written on one machine and the one
    computed on another differ by a rounding error. Names, the order of the keys, whole numbers and the
    checksums of the data files must be equal, so a change of data is always found.

    Args:
        stored: The record read from its JSON file, or a part of it.
        computed: The record computed now, passed through JSON, or the same part of it.
        rtol: The relative difference allowed between two floating-point numbers; there is no absolute one.

    Returns:
        True if they agree.
    """
    if type(stored) is not type(computed):
        return False
    if isinstance(stored, dict):
        return list(stored) == list(computed) and all(
            same_record(stored[key], computed[key], rtol) for key in stored
        )
    if isinstance(stored, list):
        return len(stored) == len(computed) and all(
            same_record(a, b, rtol) for a, b in zip(stored, computed, strict=True)
        )
    if isinstance(stored, float):
        return math.isclose(stored, computed, rel_tol=rtol, abs_tol=0.0)
    return stored == computed
