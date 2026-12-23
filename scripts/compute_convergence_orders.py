#!/usr/bin/env python3
"""Compute every order of convergence the papers quote, from the stored errors.

The orders are the result the papers report, so none is typed in by hand. Each error sequence is named in
the registry ``scripts/convergence_orders.yml`` with the data file that holds it. This script reads those
files and computes, for every sequence,

* the apparent order between each grid and the next, and between each pair the registry names,
  ``ln(e_1 / e_2) / ln(n_2 / n_1)``;
* the least-squares order, minus the slope of ``ln e`` against ``ln n`` over the grids the registry names,
  with its standard error;
* the smallest and largest apparent order between neighbouring grids over each span the registry names.

It writes the record, with the errors beside the orders, to ``scripts/compute_convergence_orders.json``, and
the TeX definitions the papers read (``\\ord{sequence:4-16}``, ``\\ord{sequence:fit}``) to the file the
registry names. With ``--check`` it writes nothing and fails if either file differs from what the stored
errors now give (the record's numbers by more than the registry's ``record_rtol``), which is how a data file changed without its orders being recomputed is caught.

Run:  conda run -n du python scripts/compute_convergence_orders.py [--check] [--show SEQUENCE]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cubic_scattering.convergence_record import (  # noqa: E402
    RegistryError,
    build_record,
    load_registry,
    render_json,
    render_tex,
    same_record,
)

REGISTRY = Path(__file__).with_name("convergence_orders.yml")
RECORD = Path(__file__).with_suffix(".json")


def show(name: str, seq: dict) -> None:
    """Print one sequence: its errors, the apparent order to each grid, and the fit."""
    print(f"{name}: {seq['description']}\n  from {seq['source']}")
    orders = [None] + [s["order"] for s in seq["successive"]]
    for n, error, order in zip(seq["n"], seq["error"], orders, strict=True):
        print(f"  n = {n:<6g} error = {error:.6e}" + ("" if order is None else f"   order = {order:.4f}"))
    for pair in seq["pairs"]:
        print(f"  apparent order {pair['from']:g} to {pair['to']:g}: {pair['order']:.4f}")
    for span in seq["spans"]:
        print(
            f"  neighbouring grids {span['from']:g} to {span['to']:g}: {span['lowest']:.4f} to {span['highest']:.4f}"
        )
    if seq["finest"] is not None:
        finest = seq["finest"]
        print(
            f"  two finest grids with an error above {finest['floor']:g}, {finest['from']:g} to {finest['to']:g}: "
            f"{finest['order']:.4f}"
        )
    if seq["fit"] is not None:
        fit = seq["fit"]
        se = "" if fit["standard_error"] is None else f" +/- {fit['standard_error']:.1e}"
        print(f"  least squares over n = {[f'{v:g}' for v in fit['n']]}: {fit['order']:.4f}{se}")


def is_current(path: Path, text: str, rtol: float) -> bool:
    """Whether a stored file is what would be written now, the record's numbers to a relative ``rtol``."""
    if not path.is_file():
        return False
    if path != RECORD:
        return path.read_text() == text
    try:
        stored = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return same_record(stored, json.loads(text), rtol)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="write nothing; fail if the stored files are stale"
    )
    parser.add_argument(
        "--show",
        action="append",
        default=[],
        metavar="SEQUENCE",
        help="print a sequence ('all' for every one)",
    )
    args = parser.parse_args()
    try:
        config = load_registry(REGISTRY)
        record = build_record(REGISTRY, ROOT)
    except RegistryError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    tex_path = ROOT / config["tex_output"]
    outputs = {RECORD: render_json(record), tex_path: render_tex(record, config["decimals"])}

    for name in args.show:
        chosen = record["sequences"] if name == "all" else {name: record["sequences"].get(name)}
        for key, seq in chosen.items():
            if seq is None:
                print(f"error: no sequence {key!r} in {REGISTRY}", file=sys.stderr)
                return 2
            show(key, seq)

    if args.check:
        rtol = config["record_rtol"]
        stale = [path for path, text in outputs.items() if not is_current(path, text, rtol)]
        for path in stale:
            print(f"stale: {path.relative_to(ROOT)} is not what the stored errors give", file=sys.stderr)
        if stale:
            print("run scripts/compute_convergence_orders.py and commit the result", file=sys.stderr)
            return 1
        print(f"{len(record['sequences'])} sequences: the record and the TeX definitions are current")
        return 0
    for path, text in outputs.items():
        path.write_text(text)
        print(f"wrote {path.relative_to(ROOT)}")
    print(f"{len(record['sequences'])} sequences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
