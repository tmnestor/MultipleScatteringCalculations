#!/usr/bin/env python3
"""What the closed forms of the touching blocks lose in the power basis, where, and why.

The coupling block of two touching cells is a sum of integrals of W(s) d^idx r^m, W a polynomial on boxes of side
2 whose corners lie on the breakpoints. Written in powers of t = s - s*, s* the singular point, every piece is a
signed sum of master integrals anchored at s* (``graded_voxel.moments``). Those are exact, but the sum cancels.
The package evaluates the same integrals in a Legendre basis (``blocks.static_term_integral_closed``); the power
basis is kept here, as what that evaluation is measured against. Four measurements, all at half-width 1:

1. BLOCKS. The static block in the power basis (master integrals and weights exact, each rounded to double; the
   signed sum of anchored boxes and the contraction in double) against the forty-digit reference of
   Mathematica/GradedVoxel_CornerReference.wl, for both fields at corner, edge and face contact.
2. PIECES. One term, d_0 d_2 d_2 r at corner contact with the degree-one field: the same evaluation in double and
   at forty digits, piece by piece.
3. CAUSE. The piece farthest from s*, t in [2, 4]^3, four ways, each against forty digits:
     A  as in 1;
     B  the moments of the piece itself, exact and then rounded; contraction in double;
     C  as B, with everything after the rounding at forty digits: rounding the weights alone, then the moments
        alone, which tells the two apart;
     D  the weight expanded about the piece's own corner, with the local moments exact and then rounded.
   And, for both fields, the far piece and the piece at s* with exact moments in local powers and in the Legendre
   polynomials of the local coordinate. Beside each error is the sum of the magnitudes of the terms, which bounds
   what rounding can do: about 1e-16 of it. An error is the largest over the entries (a, c), relative to the largest
   entry of the piece, or of the term where that is said.
4. MARCHING. The recurrences for the moments local to an edge or a face, run forwards from exact starting values and
   backwards from zero at a high degree, against exact moments. An error is relative to the moment itself. The
   backward march of a face is run from two starting degrees, since where it is unstable a higher one is worse.

Writes scripts/measure_power_basis_conditioning.json.

Run:  python -u scripts/measure_power_basis_conditioning.py
"""

import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import cache
from pathlib import Path

import mpmath as mp
import numpy as np
from numpy.typing import NDArray
from timing_record import write_record

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cubic_scattering.gauss_rules import gauss_interval  # noqa: E402
from cubic_scattering.graded_voxel import blocks  # noqa: E402
from cubic_scattering.graded_voxel.basis import SOURCE_EXPONENTS, source_exponents  # noqa: E402
from cubic_scattering.graded_voxel.moments import box_integral, face_integral, line_integral  # noqa: E402

mp.mp.dps = 40
REFERENCE = ROOT / "Mathematica" / "GradedVoxel_{stem}_reference_{cell}.json"
OFFSETS = {"corner": (1, 1, 1), "edge": (1, 1, 0), "face": (1, 0, 0)}
STEMS = {"corner": "corner", "edge": "corner", "face": "face"}  # the file that holds each contact
CELLS = {"linear": (10, 4), "quadratic": (35, 10)}  # source monomials, test functions
MEDIUM = (5000.0, 3000.0, 2500.0)  # alpha, beta, rho
TERM = (1, (0, 2, 2))  # m and the derivatives of the term taken piece by piece

Poly = tuple[Fraction, ...]  # power coefficients, lowest first
Piece = tuple[str, int, int, Poly]  # ('piece', lo, hi, polynomial in sigma) or ('delta', b, b, (jump,))


# ---- exact polynomials -----------------------------------------------------------------------------------------


def poly_mul(a: Poly, b: Poly) -> Poly:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return tuple(out)


def poly_at(a: Poly, x: int) -> Fraction:
    return sum((c * Fraction(x) ** k for k, c in enumerate(a)), Fraction(0))


def poly_deriv(a: Poly) -> Poly:
    return tuple(k * c for k, c in enumerate(a) if k) or (Fraction(0),)


@cache
def shifted(a: Poly, by: int) -> Poly:
    """The coefficients in t of a(t + by)."""
    out = [Fraction(0)] * len(a)
    for k, c in enumerate(a):
        for j in range(k + 1):
            out[j] += c * math.comb(k, j) * Fraction(by) ** (k - j)
    return tuple(out)


@cache
def correlation(e_t: int, e_s: int) -> tuple[Poly, Poly]:
    """w(sigma) = int v^e_t (v - sigma)^e_s dv on [-2, 0] and on [0, 2], exactly."""
    left, right = [Fraction(0)] * (e_t + e_s + 2), [Fraction(0)] * (e_t + e_s + 2)
    for j in range(e_s + 1):  # the term C(e_s, j) (-sigma)^j v^(e_t + e_s - j)
        n = e_t + e_s - j + 1
        lead = Fraction(math.comb(e_s, j) * (-1) ** j, n)
        for i in range(n + 1):  # v from -1 to sigma + 1, and from sigma - 1 to 1
            left[i + j] += lead * math.comb(n, i)
            right[i + j] -= lead * math.comb(n, i) * (-1) ** (n - i)
        left[j] -= lead * (-1) ** n
        right[j] += lead
    return tuple(left), tuple(right)


@cache
def axis_pieces(e_t: int, e_s: int, n_der: int) -> tuple[Piece, ...]:
    """The n_der-th derivative of w: a polynomial on each side, and the plane deltas of the second."""
    left, right = correlation(e_t, e_s)
    d_left, d_right = poly_deriv(left), poly_deriv(right)
    for _ in range(n_der):
        left, right = poly_deriv(left), poly_deriv(right)
    out: list[Piece] = [("piece", -2, 0, left), ("piece", 0, 2, right)]
    if n_der == 2:
        jumps = {
            -2: poly_at(d_left, -2),
            0: poly_at(d_right, 0) - poly_at(d_left, 0),
            2: -poly_at(d_right, 2),
        }
        out += [("delta", b, b, (jump,)) for b, jump in jumps.items()]
    return tuple(out)


# ---- the power basis -------------------------------------------------------------------------------------------


@cache
def anchored(axes: tuple[tuple[int, int], ...], n: int) -> mp.mpf:
    """int over prod [0, side_i] of prod t_i^p_i |t|^n for axes = ((power, side), ...), in ascending order."""
    (p, a), (q, b), (r, c) = axes
    return box_integral(p, q, r, a, b, c, n)


@cache
def anchored_face(axes: tuple[tuple[int, int], ...], x0: int, n: int) -> mp.mpf:
    (q, b), (r, c) = axes
    return face_integral(q, r, x0, b, c, n)


def signed_ends(lo: int, hi: int) -> list[tuple[int, int]]:
    """int_lo^hi = sum of sign * int_0^v over the ends v that are not zero."""
    return [(v, s) for v, s in ((hi, 1), (lo, -1)) if v != 0]


def exact_piece(kinds: list[Piece], sstar: tuple[int, ...], kernel: list) -> tuple[mp.mpf, float]:
    """One piece (not a plane delta) of one entry (a, c) at forty digits, summed in the power basis, and the
    largest moment met with a non-zero weight."""
    total, largest = mp.mpf(0), 0.0
    for coef, alpha, n in kernel:
        # per axis: (power, side, signed weight) over the two ends of the interval
        axes = [
            [
                (q + alpha[i], abs(v), s * w * (1 if v > 0 else (-1) ** (q + alpha[i] + 1)))
                for v, s in signed_ends(kinds[i][1] - sstar[i], kinds[i][2] - sstar[i])
                for q, w in enumerate(shifted(kinds[i][3], sstar[i]))
                if w
            ]
            for i in range(3)
        ]
        for combo in itertools.product(*axes):
            moment = anchored(tuple(sorted((q, side) for q, side, _ in combo)), n)
            largest = max(largest, float(abs(moment)))
            w = combo[0][2] * combo[1][2] * combo[2][2]
            total += mp.mpf(coef) * w.numerator / w.denominator * moment
    return total, largest


@cache
def rounded_table(n: int, size: int) -> NDArray:
    """The master integrals over [0, side]^3 rounded to double, indexed by side / 2 and power on each axis."""
    out = np.zeros((3, 3, 3, size, size, size))
    for sides in itertools.product((1, 2), repeat=3):
        for e in itertools.product(range(size), repeat=3):
            if sum(e) + n > -3:  # those that diverge are never met with a non-zero weight
                out[sides + e] = float(
                    anchored(tuple(sorted(zip(e, (2 * s for s in sides), strict=True))), n)
                )
    return out


@cache
def rounded_face_table(x0: int, n: int, size: int) -> NDArray:
    out = np.zeros((3, 3, size, size))
    for sides in itertools.product((1, 2), repeat=2):
        for e in itertools.product(range(size), repeat=2):
            if x0 or sum(e) + n > -2:
                key = tuple(sorted(zip(e, (2 * s for s in sides), strict=True)))
                out[sides + e] = float(anchored_face(key, x0, n))
    return out


def double_pieces(
    m: int, idx: tuple[int, ...], off: tuple[int, ...], n_source: int, n_test: int
) -> dict[tuple, NDArray]:
    """Every piece of a term for all (a, c), in the power basis and in double precision, by its near corner in t.

    The weights' coefficients and the master integrals are exact and each rounded to double; the signed sum over
    the anchored boxes and the contraction are done in double.
    """
    _, orders, kernel = term_setup(m, idx)
    sstar = tuple(-2 * o for o in off)
    tst, src = SOURCE_EXPONENTS[:n_test], source_exponents(n_source)
    pairs = sorted({(ta[i], sc[i]) for ta in tst for sc in src for i in range(3)})
    n_pow = max(et + es for et, es in pairs) + 2
    size = n_pow + max((max(alpha) for _, alpha, _ in kernel), default=0)
    out = {}
    for choice in itertools.product(*[range(len(axis_pieces(0, 0, o))) for o in orders]):
        kinds = [axis_pieces(0, 0, orders[i])[choice[i]] for i in range(3)]
        fixed = [i for i in range(3) if kinds[i][0] == "delta"]
        free = [i for i in range(3) if i not in fixed]
        total = np.zeros((n_test, n_source))
        for coef, alpha, n in kernel:
            x0 = kinds[fixed[0]][1] - sstar[fixed[0]] if fixed else 0
            if fixed and x0 == 0 and alpha[fixed[0]] > 0:
                continue
            factors = []
            for i in range(3):
                by_pair = {}
                for pair in pairs:
                    poly = axis_pieces(*pair, orders[i])[choice[i]][3]
                    if i in fixed:
                        by_pair[pair] = np.array(float(poly[0]) * float(x0) ** alpha[i])
                        continue
                    v = np.zeros((3, size))
                    for end, sign in signed_ends(kinds[i][1] - sstar[i], kinds[i][2] - sstar[i]):
                        for q, w in enumerate(shifted(poly, sstar[i])):
                            parity = 1 if end > 0 else (-1) ** (q + alpha[i] + 1)
                            v[abs(end) // 2, q + alpha[i]] += sign * parity * float(w)
                    by_pair[pair] = v
                factors.append(np.array([[by_pair[ta[i], sc[i]] for sc in src] for ta in tst]))
            if fixed:
                table = rounded_face_table(abs(x0), n, size)
                f, j, k = factors[fixed[0]], factors[free[0]], factors[free[1]]
                total += coef * np.einsum("ac,acyj,aczk,yzjk->ac", f, j, k, table, optimize=True)
            else:
                table = rounded_table(n, size)
                total += coef * np.einsum("acxi,acyj,aczk,xyzijk->ac", *factors, table, optimize=True)
        out[tuple(k[0] for k in kinds) + tuple(k[1] - s for k, s in zip(kinds, sstar, strict=True))] = total
    return out


def term_setup(m: int, idx: tuple[int, ...]) -> tuple[int, tuple[int, int, int], list]:
    k = blocks._moves_closed(m, idx)
    moved, rest = idx[:k], idx[k:]
    return (-1) ** k, (moved.count(0), moved.count(1), moved.count(2)), blocks.radial_monomials(m, rest)


def entry_pieces(orders: tuple[int, int, int], ta: tuple, sc: tuple) -> list[list[Piece]]:
    """Every piece of W for the entry (a, c), in one order for all entries."""
    return [list(k) for k in itertools.product(*[axis_pieces(ta[i], sc[i], orders[i]) for i in range(3)])]


def power_basis_term(m: int, idx: tuple[int, ...], off: tuple, n_source: int, n_test: int) -> NDArray:
    """U[a, c] of one static term, in the power basis and in double precision."""
    return term_setup(m, idx)[0] * sum(double_pieces(m, idx, off, n_source, n_test).values())


def block_in_power_basis(case: tuple[str, str]) -> dict:
    """Measurement 1 for (cell, contact)."""
    cell, contact = case
    n_source, n_test = CELLS[cell]
    data = json.loads(Path(str(REFERENCE).format(stem=STEMS[contact], cell=cell)).read_text())[contact]
    ref = np.array(data["block"], dtype=float).reshape(n_test, n_source, 9, 9)
    block = np.zeros_like(ref)
    for (m, idx), coef in blocks.static_term_table(*MEDIUM).items():
        u = power_basis_term(m, idx, OFFSETS[contact], n_source, n_test)
        block += u[:, :, None, None] * coef[None, None]
    err = np.linalg.norm(blocks._to_field_rows(block) - ref) / np.linalg.norm(ref)
    return {"cell": cell, "contact": contact, "error": float(err)}


def piece_by_piece() -> dict:
    """Measurement 2: the error of each piece, relative to the term's largest entry."""
    n_source, n_test = CELLS["linear"]
    _, orders, kernel = term_setup(*TERM)
    sstar = (-2, -2, -2)
    double = double_pieces(*TERM, OFFSETS["corner"], n_source, n_test)
    rows: dict[tuple, list] = {}
    for (a, ta), (c, sc) in itertools.product(
        enumerate(SOURCE_EXPONENTS[:n_test]), enumerate(source_exponents(n_source))
    ):
        for kinds in entry_pieces(orders, ta, sc):
            exact, largest = exact_piece(kinds, sstar, kernel)
            corner = tuple(k[1] - s for k, s in zip(kinds, sstar, strict=True))
            value = float(double[("piece",) * 3 + corner][a, c])
            rows.setdefault(corner, []).append((exact, value, largest))
    n_entries = n_test * n_source
    entries = [sum(rows[c][e][0] for c in rows) for e in range(n_entries)]
    size = max(abs(v) for v in entries)
    pieces = [
        {
            "near_corner_of_piece": list(corner),
            "error": float(max(abs(x - d) for x, d, _ in vals) / size),
            "largest_moment": max(v for _, _, v in vals),
            "largest_entry_over_term": float(max(abs(x) for x, _, _ in vals) / size),
        }
        for corner, vals in sorted(rows.items())
    ]
    return {
        "m": TERM[0],
        "idx": list(TERM[1]),
        "relative_to": "largest entry of the term",
        "pieces": pieces,
    }


# ---- the cause: four routes on one piece ----------------------------------------------------------------------


@cache
def piece_moment(e: tuple[int, int, int], low: int, n: int) -> mp.mpf:
    """int over [low, low + 2]^3 of t^e |t|^n, exactly (low = 0 or 2)."""
    total = mp.mpf(0)
    for ends in itertools.product(*[signed_ends(low, low + 2)] * 3):
        key = tuple(sorted((p, v) for p, (v, _) in zip(e, ends, strict=True)))
        total += math.prod(s for _, s in ends) * anchored(key, n)
    return total


@cache
def basis_moment(
    k: tuple[int, int, int], alpha: tuple[int, int, int], low: int, n: int, basis: str
) -> mp.mpf:
    """int over the piece of prod_i phi_k_i t^alpha |t|^n, exactly: phi_k a power tau^k of the local coordinate
    tau = t - low, or the Legendre polynomial P_k(tau - 1)."""
    total = mp.mpf(0)
    for j in itertools.product(*[range(ki + 1) for ki in k]):
        c = math.prod(local_poly(ki, low, basis)[ji] for ki, ji in zip(k, j, strict=True))
        if c:
            e = tuple(ji + al for ji, al in zip(j, alpha, strict=True))
            total += mp.mpf(c.numerator) / c.denominator * piece_moment(e, low, n)
    return total


@cache
def legendre_poly(k: int) -> Poly:
    """P_k(x) in powers of x, exactly."""
    a, b = (Fraction(1),), (Fraction(0), Fraction(1))
    if k == 0:
        return a
    for i in range(1, k):
        up = poly_mul((Fraction(0), Fraction(2 * i + 1, i + 1)), b)
        a, b = b, tuple(x - (Fraction(i, i + 1) * a[j] if j < len(a) else 0) for j, x in enumerate(up))
    return b


@cache
def local_poly(k: int, low: int, basis: str) -> Poly:
    """The basis function of degree k, in powers of t."""
    if basis == "power":
        return shifted(tuple(Fraction(int(i == k)) for i in range(k + 1)), -low)
    return shifted(legendre_poly(k), -low - 1)


@cache
def basis_coefficients(a: Poly, shift: int, basis: str) -> Poly:
    """a(sigma) in the basis of the local coordinate tau = sigma - shift on [0, 2], exactly."""
    if basis == "power":
        return shifted(a, shift)
    rest = list(shifted(a, shift + 1))  # in powers of x = tau - 1
    out = [Fraction(0)] * len(rest)
    for k in range(len(rest) - 1, -1, -1):
        p = legendre_poly(k)
        out[k] = rest[k] / p[k]
        for i, c in enumerate(p):
            rest[i] -= out[k] * c
    return tuple(out)


def anchored_magnitude(e: tuple[int, int, int], low: int, n: int) -> float:
    """The magnitudes of the eight anchored boxes that ``piece_moment`` sums, added up."""
    ends = [v for v, _ in signed_ends(low, low + 2)]
    return float(
        sum(anchored(tuple(sorted(zip(e, v, strict=True))), n) for v in itertools.product(ends, repeat=3))
    )


def weighted(kernel: list, w: list[Poly]) -> list[tuple[float, tuple, int, tuple[int, int, int], Fraction]]:
    """(coefficient, alpha, n, indices, product of the three weights) of every term that is not zero."""
    out = []
    for (coef, alpha, n), k in itertools.product(kernel, itertools.product(*[range(len(x)) for x in w])):
        product = w[0][k[0]] * w[1][k[1]] * w[2][k[2]]
        if product:
            out.append((coef, alpha, n, k, product))
    return out


def in_double(coef: float, w: list[Poly], k: tuple[int, int, int], moment: mp.mpf) -> float:
    """One term with its three weights and its moment each rounded to double, multiplied in double."""
    return coef * float(w[0][k[0]]) * float(w[1][k[1]]) * float(w[2][k[2]]) * float(moment)


def one_piece(case: tuple[str, str]) -> dict:
    """Measurement 3 for (cell, 'far' or 'singular'): every route's largest error over the entries, and the
    largest sum of the magnitudes of its terms."""
    cell, which = case
    n_source, n_test = CELLS[cell]
    _, orders, kernel = term_setup(*TERM)
    low, side = (2, 1) if which == "far" else (0, 0)  # side 1 is sigma in [0, 2], side 0 is [-2, 0]
    sstar, start = (-2, -2, -2), 0 if side else -2
    four_ways = cell == "linear" and which == "far"
    double = double_pieces(*TERM, OFFSETS["corner"], n_source, n_test) if four_ways else {}
    errors: dict[str, list] = {}
    magnitudes: dict[str, list] = {}
    exact_values = []
    for (a, ta), (c, sc) in itertools.product(
        enumerate(SOURCE_EXPONENTS[:n_test]), enumerate(source_exponents(n_source))
    ):
        kinds = [axis_pieces(ta[i], sc[i], orders[i])[side] for i in range(3)]
        exact, _ = exact_piece(kinds, sstar, kernel)
        exact_values.append(exact)
        routes: dict[str, mp.mpf | float] = {}
        if four_ways:
            routes["A"] = float(double[("piece",) * 3 + (2, 2, 2)][a, c])
            w = [shifted(k[3], -2) for k in kinds]
            b, only_weights, only_moments, size_a, size_b = 0.0, mp.mpf(0), mp.mpf(0), 0.0, 0.0
            for coef, alpha, n, k, product in weighted(kernel, w):
                e = tuple(q + al for q, al in zip(k, alpha, strict=True))
                moment = piece_moment(e, low, n)
                term = in_double(coef, w, k, moment)
                b += term
                rounded = mp.mpf(coef) * float(w[0][k[0]]) * float(w[1][k[1]]) * float(w[2][k[2]])
                only_weights += rounded * moment
                only_moments += mp.mpf(coef) * product.numerator / product.denominator * float(moment)
                size_a += abs(coef * float(product)) * anchored_magnitude(e, low, n)
                size_b += abs(term)
            routes |= {"B": b, "C weights rounded": only_weights, "C moments rounded": only_moments}
            magnitudes.setdefault("A", []).append(size_a)
            magnitudes.setdefault("B", []).append(size_b)
        for basis in ("power", "legendre"):
            w = [basis_coefficients(k[3], start, basis) for k in kinds]
            terms = [
                in_double(coef, w, k, basis_moment(k, alpha, low, n, basis))
                for coef, alpha, n, k, _ in weighted(kernel, w)
            ]
            routes[f"local {basis}"] = sum(terms)
            magnitudes.setdefault(f"local {basis}", []).append(sum(abs(x) for x in terms))
        for name, value in routes.items():
            errors.setdefault(name, []).append(abs(value - exact))
    size = max(abs(v) for v in exact_values)
    return {
        "cell": cell,
        "piece": which,
        "relative_to": "largest entry of the piece",
        "errors": {name: float(max(e) / size) for name, e in errors.items()},
        "sum_of_magnitudes": {name: float(max(e) / size) for name, e in magnitudes.items()},
    }


# ---- marching --------------------------------------------------------------------------------------------------


@cache
def edge_moment(r: int, a2: int, low: int, n: int) -> mp.mpf:
    """int_0^1 u^r (a2 + (u + low)^2)^(n/2) du, exactly."""
    total = mp.mpf(0)
    for j in range(r + 1):
        part = line_integral(j, a2, low + 1, n) - (line_integral(j, a2, low, n) if low else 0)
        total += math.comb(r, j) * (-low) ** (r - j) * part
    return total


EDGE_DEGREE, EDGE_START = 20, 140
FACE_DEGREE, FACE_STARTS = 8, (40, 70)


def march_edge(a2: int, low: int, n: int, top: int, start: int) -> dict:
    """Both directions of the edge recurrence: the largest relative error over the degrees 0 to top."""
    exact = [edge_moment(r, a2, low, n) for r in range(top + 1)]
    rho2, q0, q1 = a2 + low * low, float(a2 + low * low), float(a2 + (low + 1) ** 2)
    power = (n + 2) / 2

    def rhs(r: int) -> float:
        return q1**power - (q0**power if r == 0 else 0.0)

    fwd: list[float] | None = [float(exact[0]), float(exact[1])]
    for r in range(1, top):
        if r + n + 2 == 0:
            fwd = None
            break
        fwd.append((rhs(r) - low * (2 * r + n + 2) * fwd[r] - r * rho2 * fwd[r - 1]) / (r + n + 2))
    back = [0.0] * (start + 2)
    for r in range(start, 0, -1):
        back[r - 1] = (rhs(r) - (r + n + 2) * back[r + 1] - low * (2 * r + n + 2) * back[r]) / (r * rho2)

    def worst(v: list[float]) -> float:
        return float(max(abs(mp.mpf(v[r]) - exact[r]) / exact[r] for r in range(top + 1)))

    return {
        "a2": a2,
        "low": low,
        "n": n,
        "distance_over_length": math.sqrt(rho2),
        "forward": worst(fwd) if fwd else "zero divisor",
        "backward": worst(back),
    }


@cache
def face_moment(q: int, r: int, c: int, ly: int, lz: int, n: int) -> mp.mpf:
    """int over [0, 1]^2 of u^q v^r (c^2 + (u + ly)^2 + (v + lz)^2)^(n/2), exactly."""
    total = mp.mpf(0)
    for j, k in itertools.product(range(q + 1), range(r + 1)):
        w = math.comb(q, j) * math.comb(r, k) * (-ly) ** (q - j) * (-lz) ** (r - k)
        if w:
            for (y, sy), (z, sz) in itertools.product(signed_ends(ly, ly + 1), signed_ends(lz, lz + 1)):
                total += w * sy * sz * anchored_face(tuple(sorted(((j, y), (k, z)))), c, n)
    return total


def march_face(case: tuple[int, int, int, int]) -> dict:
    """Both directions of the face recurrence along y: the largest relative error over degrees up to 8."""
    c, ly, lz, n = case
    top, deep = FACE_DEGREE, max(FACE_STARTS)
    rho2 = c * c + ly * ly + lz * lz
    # the edge moments on the faces u = 1 and u = 0, stably by a Gauss rule: they are data here, not the subject
    v, w = gauss_interval(80, 0.0, 1.0)
    near, far = c * c + ly * ly + (v + lz) ** 2, c * c + (ly + 1) ** 2 + (v + lz) ** 2
    e_far = [float(w @ (v**r * far ** ((n + 2) / 2))) for r in range(deep + 1)]
    e_near = [float(w @ (v**r * near ** ((n + 2) / 2))) for r in range(deep + 1)]

    def rhs(q: int, r: int) -> float:
        return e_far[r] - (e_near[r] if q == 0 else 0.0)

    exact = {
        (q, r): face_moment(q, r, c, ly, lz, n) for q, r in itertools.product(range(top + 1), repeat=2)
    }
    # forwards in q: each step needs r + 2 of the row before last, so the starting rows are longer
    reach = 2 * top
    f = np.zeros((top + 1, reach + 1))
    for q, r in itertools.product((0, 1), range(reach + 1)):
        f[q, r] = float(face_moment(q, r, c, ly, lz, n))
    for q in range(1, top):
        for r in range(reach - 2 * ((q + 1) // 2) + 1):
            cross = rho2 * f[q - 1, r] + 2 * ly * f[q, r] + 2 * lz * f[q - 1, r + 1] + f[q - 1, r + 2]
            f[q + 1, r] = (rhs(q, r) - q * cross - (n + 2) * ly * f[q, r]) / (q + n + 2)
    # backwards in q from zero, each row by back-substitution in r
    backward = {}
    for first in FACE_STARTS:
        b = np.zeros((first + 2, first + 3))
        for q in range(first, 0, -1):
            for r in range(first, -1, -1):
                known = rhs(q, r) - (q + n + 2) * b[q + 1, r] - ly * (2 * q + n + 2) * b[q, r]
                b[q - 1, r] = (known / q - 2 * lz * b[q - 1, r + 1] - b[q - 1, r + 2]) / rho2
        backward[first] = b

    def worst(t: NDArray) -> float:
        return float(max(abs(mp.mpf(float(t[k])) - x) / x for k, x in exact.items()))

    return {
        "c": c,
        "low": [ly, lz],
        "n": n,
        "distance_over_side": math.sqrt(rho2),
        "forward": worst(f),
        "backward": {str(first): worst(b) for first, b in backward.items()},
    }


EDGES = [(a2, low, n) for a2, low in ((1, 0), (1, 1), (2, 1), (4, 1), (5, 1)) for n in (-3, -1, 1)]
FACES = [
    (c, ly, lz, n)
    for c, ly, lz in (
        (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 1, 1)
    )
    for n in (-1, 1)
]  # fmt: skip


def main() -> int:
    piece_cases = [(cell, which) for cell in CELLS for which in ("far", "singular")]
    with ProcessPoolExecutor() as pool:
        blocks_run = [pool.submit(block_in_power_basis, (c, o)) for c in CELLS for o in OFFSETS]
        pieces_run = pool.submit(piece_by_piece)
        cause_run = [pool.submit(one_piece, case) for case in piece_cases]
        faces_run = [pool.submit(march_face, case) for case in FACES]
        edges = [march_edge(*case, top=EDGE_DEGREE, start=EDGE_START) for case in EDGES]
        faces = [f.result() for f in faces_run]
        cause = [f.result() for f in cause_run]
        pieces = pieces_run.result()
        block_rows = [f.result() for f in blocks_run]
    print("1. static block in the power basis against the reference")
    for r in block_rows:
        print(f"   {r['cell']:9s} {r['contact']:6s} {r['error']:.1e}")
    print("2. one term piece by piece, relative to its largest entry")
    for r in pieces["pieces"]:
        print(
            f"   piece at {r['near_corner_of_piece']}: {r['error']:.1e}, largest moment {r['largest_moment']:.1e}"
        )
    print("3. one piece, each route, relative to its largest entry")
    for r in cause:
        print(
            f"   {r['cell']:9s} {r['piece']:8s} "
            + "  ".join(f"{k} {e:.1e}" for k, e in r["errors"].items())
        )
        sums = "  ".join(f"{k} {e:.1e}" for k, e in r["sum_of_magnitudes"].items())
        print(f"      sum of magnitudes {sums}")
    print("4. marching, relative to each moment")
    for r in edges:
        fwd = r["forward"] if isinstance(r["forward"], str) else f"{r['forward']:.1e}"
        print(
            f"   edge a2 = {r['a2']}, low = {r['low']}, n = {r['n']:2d}, distance {r['distance_over_length']:.2f}: "
            f"forward {fwd}, backward {r['backward']:.1e}"
        )
    for r in faces:
        print(
            f"   face c = {r['c']}, low = {r['low']}, n = {r['n']:2d}, distance {r['distance_over_side']:.2f}: "
            f"forward {r['forward']:.1e}, backward "
            + ", ".join(f"{e:.1e} from {first}" for first, e in r["backward"].items())
        )
    marching = {"edge_degree": EDGE_DEGREE, "edge_start": EDGE_START, "face_degree": FACE_DEGREE}
    marching |= {"edges": edges, "faces": faces}
    write_record(__file__, {"blocks": block_rows, "one_term": pieces, "cause": cause, "marching": marching})
    return 0


if __name__ == "__main__":
    sys.exit(main())
