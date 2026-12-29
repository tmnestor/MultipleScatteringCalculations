#!/usr/bin/env python3
"""The master integrals of the Integrals paper, sec:blocks, as values of hypergeometric functions (sec:constants).

With H_b(x) = 2F1(1/2, b; 3/2; -x^2) and F2 the second function of Appell, the paper states:

1. an edge integral is L[0; A; c; n] = c A^n H_{-n/2}(c/A), arsinh x = x H_{1/2}(x) and arctan x = x H_1(x);
2. pi = 2 sqrt 3 H_1(1/sqrt 3), ln(1 + sqrt 2) = H_{1/2}(1) and ln(2 + sqrt 3) = sqrt 2 H_{1/2}(1/sqrt 2);
3. a face integral J[q, r; a; b, c; n] is a^n b^(q+1) c^(r+1) / ((q+1) (r+1)) times
   F2(-n/2; (q+1)/2, (r+1)/2; (q+3)/2, (r+3)/2; -b^2/a^2, -c^2/a^2), and a box integral is a sum of three.

The first and third are compared with the recurrences of ``graded_voxel.moments``, for odd n.  For powers that are not
whole, which the recurrences do not reach, the box is compared with an integral over one variable: for n < 0

    |t|^n = 2 / Gamma(-n/2) int_0^inf u^(-n-1) exp(-u^2 |t|^2) du,

which splits the box into a product of three incomplete gamma functions (Bailey, Borwein and Crandall, 2010, do so
for the plain power on the unit cube).  F2 is evaluated by its double integral, one variable of which gives a 2F1, as the
arguments lie outside the region where its series converges.

Writes scripts/check_hypergeometric_forms.json, the largest relative difference of each comparison.

Run (some seconds):  PYTHONPATH=. python scripts/check_hypergeometric_forms.py
"""

import itertools
import sys
from collections.abc import Iterable
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing_record import write_record  # noqa: E402

from cubic_scattering.graded_voxel.moments import box_integral, face_integral, line_integral  # noqa: E402

DIGITS = 20
HALF = mp.mpf(1) / 2


def edge_function(b: mp.mpf, x: mp.mpf) -> mp.mpf:
    """H_b(x) = 2F1(1/2, b; 3/2; -x^2)."""
    return mp.hyp2f1(HALF, b, 3 * HALF, -x * x)


def appell_f2(alpha: mp.mpf, b1: mp.mpf, b2: mp.mpf, x: mp.mpf, y: mp.mpf) -> mp.mpf:
    """F2(alpha; b1, b2; b1 + 1, b2 + 1; x, y) for x, y <= 0, by its double integral."""

    def inner(t: mp.mpf) -> mp.mpf:
        # u = t^2 takes away the root at the origin that b1 = 1/2 leaves
        rest = 1 - x * t * t
        return 2 * b1 * t ** (2 * b1 - 1) * rest ** (-alpha) * mp.hyp2f1(alpha, b2, b2 + 1, y / rest)

    return mp.quad(inner, [0, 1])


def face(q: int, r: int, a: int, b: int, c: int, n: mp.mpf) -> mp.mpf:
    """J[q, r; a; b, c; n] through F2."""
    x, y = -mp.mpf(b * b) / a**2, -mp.mpf(c * c) / a**2
    value = appell_f2(-n / 2, mp.mpf(q + 1) / 2, mp.mpf(r + 1) / 2, x, y)
    return mp.mpf(a) ** n * mp.mpf(b) ** (q + 1) * mp.mpf(c) ** (r + 1) / ((q + 1) * (r + 1)) * value


def box(p: int, q: int, r: int, a: int, b: int, c: int, n: mp.mpf) -> mp.mpf:
    """I[p, q, r; a, b, c; n] as three faces."""
    total = (
        mp.mpf(a) ** (p + 1) * face(q, r, a, b, c, n)
        + mp.mpf(b) ** (q + 1) * face(p, r, b, a, c, n)
        + mp.mpf(c) ** (r + 1) * face(p, q, c, a, b, n)
    )
    return total / (p + q + r + n + 3)


def box_by_gaussians(powers: tuple[int, ...], sides: tuple[int, ...], n: mp.mpf) -> mp.mpf:
    """The same box for n < 0, by the integral over u."""

    def integrand(u: mp.mpf) -> mp.mpf:
        out = u ** (-n - 1)
        for p, a in zip(powers, sides, strict=True):
            out *= mp.gammainc(mp.mpf(p + 1) / 2, 0, (u * a) ** 2) / (2 * u ** (p + 1))
        return out

    return 2 / mp.gamma(-n / 2) * mp.quad(integrand, [0, HALF, 1, 2, 4, 8, 16, mp.inf])


def worst(pairs: Iterable[tuple[mp.mpf, mp.mpf]]) -> float:
    """The largest relative difference."""
    return float(max(abs(a / b - 1) for a, b in pairs))


def comparisons() -> dict[str, float]:
    """The largest relative difference of each statement."""
    root2, root3 = mp.sqrt(2), mp.sqrt(3)
    odd = (-3, -1, 1, 3)
    return {
        "edges": worst(
            (
                c * mp.sqrt(a2) ** n * edge_function(-mp.mpf(n) / 2, c / mp.sqrt(a2)),
                line_integral(0, a2, c, n),
            )
            for a2, c, n in itertools.product((4, 8, 20), (2, 4), odd)
        ),
        "arsinh and arctan": worst(
            pair
            for x in (mp.mpf(1) / 3, mp.mpf(1), mp.mpf(3))
            for pair in (
                (x * edge_function(HALF, x), mp.asinh(x)),
                (x * edge_function(mp.mpf(1), x), mp.atan(x)),
            )
        ),
        "three constants": worst(
            [
                (2 * root3 * edge_function(mp.mpf(1), 1 / root3), +mp.pi),
                (edge_function(HALF, mp.mpf(1)), mp.log(1 + root2)),
                (root2 * edge_function(HALF, 1 / root2), mp.log(2 + root3)),
            ]
        ),
        "faces": worst(
            (face(q, r, *sides, mp.mpf(n)), face_integral(q, r, *sides, n))
            for q, r, sides, n in itertools.product(
                (0, 1, 2), (0, 1), ((2, 2, 2), (4, 2, 2), (2, 4, 2)), odd
            )
        ),
        "boxes, odd powers": worst(
            (box(*powers, 2, b, 2, mp.mpf(n)), box_integral(*powers, 2, b, 2, n))
            for powers, b, n in itertools.product(
                ((0, 0, 0), (1, 0, 0), (1, 1, 1), (2, 1, 0)), (2, 4), (-1, 1, 3)
            )
        ),
        "boxes, other powers": worst(
            (box(*powers, *sides, n), box_by_gaussians(powers, sides, n))
            for powers, sides, n in itertools.product(
                ((0, 0, 0), (1, 0, 0), (2, 1, 0)), ((1, 1, 1), (2, 4, 2)), (-HALF, -5 * HALF)
            )
        ),
    }


def main() -> int:
    mp.mp.dps = DIGITS
    found = comparisons()
    for name, value in found.items():
        print(f"{name:24s} {value:.1e}")
    write_record(__file__, {"digits": DIGITS, "largest_relative_difference": found})
    return 0


if __name__ == "__main__":
    sys.exit(main())
