"""Audit: the stable evaluation against quadrature at self, face, edge and corner contact, term by term.

Paper 2 (ExactCouplingIntegrals), "Self and face contact": for all 41 static terms and all pairs of the degree-one
field, at h = 1.25 (so that the physical scaling of each piece by powers of h is checked too), the largest
difference relative to the largest entry of each term, worst and median over the terms. Quadrature: Duffy
pyramids and Gauss rules of 20 points per axis (now from the 30-digit table of cubic_scattering.gauss_rules).

The degree-two field is compared the same way at self and face contact, which the forty-digit reference does
not cover. Writes scripts/audit_self_face_contact.json.

Run:  PYTHONPATH=. python scripts/audit_self_face_contact.py
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from timing_record import write_record

from cubic_scattering.effective_contrasts import ReferenceMedium
from cubic_scattering.graded_voxel import blocks

H = 1.25
REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)


CONTACTS = {"self": (0, 0, 0), "face": (1, 0, 0), "edge": (1, 1, 0), "corner": (1, 1, 1)}
FIELDS = {"degree one": (10, 4), "degree two": (35, 10)}  # source monomials, test functions
CASES = [("degree one", c) for c in CONTACTS] + [("degree two", c) for c in ("self", "face")]


def compare(case: tuple[str, str]) -> dict:
    """The largest difference of the two routes in each static term, relative to the term's largest entry."""
    field, contact = case
    n_source, n_test = FIELDS[field]
    off = CONTACTS[contact]
    errs = {}
    for m, idx in sorted(blocks.static_term_table(REF.alpha, REF.beta, REF.rho)):
        closed = blocks.static_term_integral_closed(m, idx, off, H, n_source, n_test)
        quad = blocks.static_term_integral(m, idx, off, H, 20, n_source, n_test)
        scale = np.abs(quad).max()
        if scale > 0:
            errs[f"m={m} {idx}"] = float(np.abs(closed - quad).max() / scale)
    values = list(errs.values())
    return {
        "field": field,
        "contact": contact,
        "worst": max(values),
        "median": float(np.median(values)),
        "terms": errs,
    }


def main() -> None:
    with ProcessPoolExecutor(max_workers=len(CASES)) as pool:
        rows = list(pool.map(compare, CASES))
    for r in rows:
        print(
            f"{r['field']}, {r['contact']:6s}: worst term {r['worst']:.1e}, median {r['median']:.1e} "
            f"({len(r['terms'])} terms)"
        )
    write_record(__file__, {"h": H, "gauss_points": 20, "rows": rows})


if __name__ == "__main__":
    main()
