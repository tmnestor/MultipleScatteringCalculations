"""Audit: the stable evaluation against quadrature at self, face, edge and corner contact, term by term.

Paper 2 (ExactCouplingIntegrals), "Self and face contact": for all 41 static terms and all pairs of the degree-one
field, at h = 1.25 (so that the physical scaling of each piece by powers of h is checked too), the largest
difference relative to the largest entry of each term, worst and median over the terms. Quadrature: Duffy
pyramids and Gauss rules of 20 points per axis (now from the 30-digit table of cubic_scattering.gauss_rules).

The degree-two field is compared the same way at self and face contact, which the forty-digit reference does
not cover.

There both routes are also judged against a second reference, the derivatives of one scalar function in the offset
between the cells (Mathematica/CubeIntegrals_Tests.wl, 20 digits kept): every term, and the static block, whose terms
are summed at 40 digits. Writes scripts/audit_self_face_contact.json.

Run:  PYTHONPATH=. python scripts/audit_self_face_contact.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import numpy as np
from timing_record import write_record

from cubic_scattering.effective_contrasts import ReferenceMedium
from cubic_scattering.graded_voxel import blocks
from cubic_scattering.graded_voxel.basis import field_in_monomials

H = 1.25
REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
OFFSET_REFERENCE = Path(__file__).resolve().parents[1] / "Mathematica" / "CubeIntegrals_Tests.json"


CONTACTS = {"self": (0, 0, 0), "face": (1, 0, 0), "edge": (1, 1, 0), "corner": (1, 1, 1)}
FIELDS = {"degree one": (10, 4), "degree two": (35, 10)}  # source monomials, test functions
CASES = [("degree one", c) for c in CONTACTS] + [("degree two", c) for c in ("self", "face")]


def offset_reference(
    contact: str, n_source: int, n_test: int
) -> dict[tuple[int, tuple[int, ...]], np.ndarray]:
    """Every static term at half-width H, from the derivatives in the offset: 20 digits, as mpmath numbers."""
    return {
        (term["m"], tuple(term["idx"])): np.array(
            [[mp.mpf(x) for x in row[:n_source]] for row in term["U"][:n_test]]
        )
        * mp.mpf(H) ** (6 + term["m"] - len(term["idx"]))
        for term in json.loads(OFFSET_REFERENCE.read_text())["moments"][contact]
    }


def block_errors(case: tuple[str, str], exact: dict) -> dict[str, float]:
    """The static block of both routes against the reference's terms, summed at 40 digits (Frobenius norm)."""
    n_source, n_test = FIELDS[case[0]]
    off = CONTACTS[case[1]]
    block = np.full((n_test * n_source, 81), mp.mpf(0))
    for key, coefficient in blocks.static_term_table(REF.alpha, REF.beta, REF.rho).items():
        block = block + np.outer(exact[key].ravel(), [mp.mpf(x) for x in coefficient.ravel()])
    block = block.reshape(n_test, -1)
    if n_test == 10:  # the rows of near_block are those of the field, not of the monomials
        block = np.array([[mp.mpf(x) for x in row] for row in field_in_monomials(10)]) @ block
    whole = block.reshape(n_test, n_source, 9, 9).astype(float)
    omega = 1e-12 * REF.beta / H
    routes = {
        "stable": blocks.near_block_series(off, H, omega, REF, n_source, n_test).real,
        "quadrature": blocks.near_block(off, H, omega, REF, n_q=20, n_source=n_source, n_test=n_test).real,
    }
    return {k: float(np.linalg.norm(v - whole) / np.linalg.norm(whole)) for k, v in routes.items()}


def compare(case: tuple[str, str]) -> tuple[dict, dict | None]:
    """The two routes against each other and, at self and face contact, each against the offset reference.

    Every difference is the largest in a static term, relative to the term's largest entry.
    """
    field, contact = case
    n_source, n_test = FIELDS[field]
    off = CONTACTS[contact]
    errs: dict[str, float] = {}
    judged: dict[str, list[float]] = {"stable": [], "quadrature": []}
    with mp.workdps(40):
        exact = offset_reference(contact, n_source, n_test) if contact in ("self", "face") else {}
        for m, idx in sorted(blocks.static_term_table(REF.alpha, REF.beta, REF.rho)):
            closed = blocks.static_term_integral_closed(m, idx, off, H, n_source, n_test)
            quad = blocks.static_term_integral(m, idx, off, H, 20, n_source, n_test)
            scale = np.abs(quad).max()
            if scale > 0:
                errs[f"m={m} {idx}"] = float(np.abs(closed - quad).max() / scale)
            if exact:
                reference = exact[m, idx].astype(float)
                for route, value in (("stable", closed), ("quadrature", quad)):
                    judged[route].append(float(np.abs(value - reference).max() / np.abs(reference).max()))
        values = list(errs.values())
        row = {
            "field": field,
            "contact": contact,
            "worst": max(values),
            "median": float(np.median(values)),
            "terms": errs,
        }
        if not exact:
            return row, None
        return row, {
            "field": field,
            "contact": contact,
            "terms": len(judged["stable"]),
            "worst_term": {k: max(v) for k, v in judged.items()},
            "median_term": {k: float(np.median(v)) for k, v in judged.items()},
            "block": block_errors(case, exact),
        }


def main() -> None:
    with ProcessPoolExecutor(max_workers=len(CASES)) as pool:
        both = list(pool.map(compare, CASES))
    rows = [row for row, _ in both]
    judged = [r for _, r in both if r is not None]
    for r in rows:
        print(
            f"{r['field']}, {r['contact']:6s}: worst term {r['worst']:.1e}, median {r['median']:.1e} "
            f"({len(r['terms'])} terms)"
        )
    for r in judged:
        print(f"{r['field']}, {r['contact']}, against the offset reference ({r['terms']} terms):")
        for route in ("stable", "quadrature"):
            print(
                f"  {route:10s} worst term {r['worst_term'][route]:.1e}, median {r['median_term'][route]:.1e}, "
                f"block {r['block'][route]:.1e}"
            )
    write_record(__file__, {"h": H, "gauss_points": 20, "rows": rows, "against_offset_reference": judged})


if __name__ == "__main__":
    main()
