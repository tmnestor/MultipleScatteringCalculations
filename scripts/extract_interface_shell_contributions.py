#!/usr/bin/env python3
"""The shell contributions of the interface plane-wave integrals, from the stored 40-digit references.

``scripts/measure_interface_omega2_subtraction.py`` stores, in
``scripts/data/interface_omega2_reference_{R,T}.json``, the 9 x 9 integral of each kernel over each shell of
the lateral wavenumber (q h from 10 to 320, doubling) and over the part below q h = 10. This script reduces
those to the sequences the tables quote: for each frequency and each remainder, the largest entry of each
shell's contribution relative to the largest entry of the whole block,

    Y               the dynamic kernel,
    Y_less_Y0       less its static part,
    Y_less_Y0_Y1    less its static part and the omega^2 term,

against the lower edge of the shell. Where a remainder's integrand falls as q^-(s+1), its shells fall by
2^s from one to the next, so the apparent order between neighbouring shells, log2(previous / this), is s: the
power of the cutoff at which the truncated integral converges.

OUTPUT: scripts/extract_interface_shell_contributions.json,
    <R|T>.w<omega>.<remainder> = {"n": lower edges q h, "error": contributions}.

Run:  python scripts/extract_interface_shell_contributions.py [--check]
      --check writes nothing and exits 1 if the stored output is not what the references give.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).with_suffix(".json")


def _matrix(packed: dict[str, list[list[float]]]) -> np.ndarray:
    return np.array(packed["re"]) + 1j * np.array(packed["im"])


def contributions(kind: str) -> dict[str, dict[str, dict[str, list[float]]]]:
    """The shell contributions of the reflected (R) or transmitted (T) block, for each stored frequency."""
    ref = json.loads((HERE / "data" / f"interface_omega2_reference_{kind}.json").read_text())
    shells = [{name: _matrix(m) for name, m in shell.items()} for shell in ref["shells"]]
    edges = [float(a) for a in ref["cuts_qh"][:-1]]
    out = {}
    for om_key, low in ref["low"].items():
        om = float(om_key)
        scale = np.abs(_matrix(low) + sum(s[om_key] for s in shells)).max()
        parts = {
            "Y": [s[om_key] for s in shells],
            "Y_less_Y0": [s[om_key] - s["Y0"] for s in shells],
            "Y_less_Y0_Y1": [s[om_key] - s["Y0"] - om**2 * s["Y1"] for s in shells],
        }
        out[f"w{om:g}"] = {
            name: {"n": edges, "error": [float(np.abs(m).max() / scale) for m in mats]}
            for name, mats in parts.items()
        }
    return out


def main() -> int:
    record = {
        "script": Path(__file__).name,
        "note": "<R|T>.w<omega>.<remainder> = {n, error}: n the lower edge q h of each shell, error the largest "
        "entry of the shell's contribution over the largest entry of the block",
        "R": contributions("R"),
        "T": contributions("T"),
    }
    text = json.dumps(record, indent=1) + "\n"
    if "--check" in sys.argv[1:]:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"STALE: {OUT} is not what the stored references give; run this script without --check")
            return 1
        print(f"{OUT.name} is current")
        return 0
    OUT.write_text(text)
    for kind in ("R", "T"):
        for om, parts in record[kind].items():
            for name, seq in parts.items():
                e = seq["error"]
                orders = "  ".join(f"{np.log2(a / b):.2f}" for a, b in zip(e, e[1:], strict=False))
                print(
                    f"{kind} {om:>4} {name:<13} " + "  ".join(f"{v:.2e}" for v in e) + f"   orders {orders}"
                )
    print(f"written {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
