#!/usr/bin/env python3
"""The published box integrals against this package's: which closed forms and recurrences are the same.

Bailey, Borwein and Crandall (J. Comput. Appl. Math. 206, 2007, 196-208; Math. Comp. 79, 2010, 1839-1866) study,
on the unit cube, B_3(s) = <|r|^s>, the mean power of the distance from a corner, and Delta_3(s) = <|r - q|^s>, the
mean power of the distance between two points of the cube. This script compares, at forty digits:

1. their closed forms of B_3(-1) and of Delta_3(s) at s = -1, 1 and 3 with ``moments.box_integral``;
2. the simplest moment of the self cell, int int |x - y|^-1 over the cell of side 2, with 2^5 Delta_3(-1);
3. their recurrences (37) and (38) of 2010, for the two-dimensional functions C_{2,0} and C_{2,2}, with
   ``moments.face_integral`` and ``moments.line_integral``;
4. Delta_3(s) at s = -1, 1, 3 and 5 with integer combinations of 1, pi, sqrt 2, sqrt 3, ln(1 + sqrt 2) and
   ln(2 + sqrt 3), found by an integer-relation search.

Writes scripts/check_box_integral_literature.json.

Run:  python scripts/check_box_integral_literature.py
"""

import itertools
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing_record import write_record  # noqa: E402

from cubic_scattering.graded_voxel.moments import box_integral, face_integral, line_integral  # noqa: E402

DIGITS = 38
CONSTANTS = ("1", "pi", "sqrt2", "sqrt3", "ln(1+sqrt2)", "ln(2+sqrt3)")


def constants() -> list[mp.mpf]:
    """The six constants, in the order of ``CONSTANTS``."""
    return [mp.mpf(1), +mp.pi, mp.sqrt(2), mp.sqrt(3), mp.log(1 + mp.sqrt(2)), mp.log(2 + mp.sqrt(3))]


def pair_mean(s: int, side: int = 1) -> mp.mpf:
    """int int |x - y|^s over two copies of the cube of the given side; for side 1 it is Delta_3(s).

    The difference t = x - y has the weight prod(side - |t_k|), so that eight octants give one box integral each.
    """
    total = mp.mpf(0)
    for e in itertools.product((0, 1), repeat=3):
        total += (-1) ** sum(e) * side ** (3 - sum(e)) * box_integral(*e, side, side, side, s)
    return 8 * total


def published() -> dict[str, tuple[mp.mpf, mp.mpf]]:
    """(printed closed form, this package's value) for each entry of the tables compared."""
    _, pi, s2, s3, l2, l3 = constants()
    ratio = mp.log((1 + s3) / s2)
    q = mp.mpf
    return {
        "B3(-1), 2007": (-pi / 4 - mp.log(2) / 2 + mp.log(5 + 3 * s3), box_integral(0, 0, 0, 1, 1, 1, -1)),
        "B3(-1), 2010": (-pi / 4 + q(3) / 2 * l3, box_integral(0, 0, 0, 1, 1, 1, -1)),
        "Delta3(-1), 2010": (
            q(2) / 5 - 2 * pi / 3 + 2 * s2 / 5 - 4 * s3 / 5 + 2 * l2 + 12 * ratio - 4 * l3,
            pair_mean(-1),
        ),
        "Delta3(1), 2007": (
            q(4) / 105 + 17 * s2 / 105 - 2 * s3 / 35 + l2 / 5 + 2 * l3 / 5 - pi / 15,
            pair_mean(1),
        ),
        "Delta3(3), 2010": (
            q(1) / 105 - 2 * pi / 105 + 73 * s2 / 840 + s3 / 35 + 3 * l2 / 56 + 13 * ratio / 35,
            pair_mean(3),
        ),
    }


def recurrences() -> dict[str, float]:
    """The largest relative residual of (37) and (38) over faces at distance 1 to 3 and powers -1 to 5."""
    worst = {"(37)": mp.mpf(0), "(38)": mp.mpf(0)}
    for a, s in itertools.product((1, 2, 3), (-1, 1, 3, 5)):
        left = a * a * s * face_integral(0, 0, a, 1, 1, s - 2)
        right = (s + 2) * face_integral(0, 0, a, 1, 1, s) - 2 * line_integral(0, a * a + 1, 1, s)
        worst["(37)"] = max(worst["(37)"], abs(left / right - 1))
        left = s * face_integral(1, 1, a, 1, 1, s - 2)
        right = line_integral(1, a * a + 1, 1, s) - line_integral(1, a * a, 1, s)
        worst["(38)"] = max(worst["(38)"], abs(left / right - 1))
    return {name: float(v) for name, v in worst.items()}


def integer_relation(s: int) -> dict:
    """Delta_3(s) as (integers . constants) / denominator, with its residual."""
    value = pair_mean(s)
    relation = mp.pslq([value, *constants()], maxcoeff=10**5, maxsteps=10**5)
    if relation is None or relation[0] == 0:
        raise ValueError(f"no integer relation found for Delta_3({s})")
    sign = 1 if relation[0] > 0 else -1
    denominator, numerators = abs(relation[0]), [-sign * c for c in relation[1:]]
    combination = sum(n * c for n, c in zip(numerators, constants(), strict=True)) / denominator
    return {
        "s": s,
        "value": mp.nstr(value, 20),
        "denominator": denominator,
        "numerators": dict(zip(CONSTANTS, numerators, strict=True)),
        "residual": float(abs(combination / value - 1)),
    }


def main() -> int:
    mp.mp.dps = DIGITS
    forms = {name: float(abs(a / b - 1)) for name, (a, b) in published().items()}
    self_moment = float(abs(pair_mean(-1, side=2) / (32 * pair_mean(-1)) - 1))
    steps = recurrences()
    relations = [integer_relation(s) for s in (-1, 1, 3, 5)]
    for name, e in (forms | {"self moment against 32 Delta3(-1)": self_moment} | steps).items():
        print(f"{name:36s} {e:.1e}")
    for r in relations:
        print(f"Delta3({r['s']}) = {r['numerators']} / {r['denominator']}, residual {r['residual']:.1e}")
    record = {"digits": DIGITS, "closed_forms": forms, "self_moment": self_moment}
    write_record(__file__, record | {"recurrences_2010": steps, "six_constants": relations})
    return 0


if __name__ == "__main__":
    sys.exit(main())
