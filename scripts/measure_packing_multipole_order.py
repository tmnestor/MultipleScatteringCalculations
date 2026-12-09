"""Which multipole order a small elastic sphere needs: the quadrupole is of leading order when the shear
modulus differs.

THE CLAIM UNDER TEST.  In the long-wave limit a small inclusion radiates as three sources of the same
order in k b (b its radius): a change of bulk modulus is an isotropic stress and radiates as a monopole
(n = 0), a change of density is a force and radiates as a dipole (n = 1), and a change of shear modulus is
a deviatoric stress and radiates as a quadrupole (n = 2). A scheme of small spheres truncated at n = 1
therefore loses a term of leading order wherever the shear modulus differs, and cannot converge, while one
truncated at n = 2 holds every leading term.

PART A, one sphere.  The Mie response of one small sphere to a unit P wave, split by order n: the largest
length of the far-field vector (P or S, over 200 directions) of the terms of order n alone, as a fraction
of that of the whole, at k_S b = 0.5, 0.25 and 0.125; and the exponent with which each order's amplitude
falls with the radius between the last two (the frequency is fixed and b is varied, so a source of
leading order, of amplitude k^2 b^3, has exponent 3). Three media: the standard contrast, the standard
contrast with the shear modulus unchanged, and a change of shear modulus alone. Before it, the first-order
formula that explains the three sources is checked on a sphere of k_S b = 0.01 at a thousandth of the
standard contrast (first_order_check).

PART B, the packing.  The sharp sphere of ``measure_sphere_packing_vs_voxels.py`` (touching spheres at
the centres of the cells, contrast times the cell's volume fraction over pi / 6) at k_S a = 2, with the
same three media, truncated at n = 1 and at n = 2, on grids of 4, 6 and 8 across. The reference is the
large sphere's own Mie solution, as a cluster of one sphere at order 10, which
``measure_sphere_packing_vs_voxels.py`` holds to the exact radial reference to 5e-15.

Run (seismic env):
    conda run -n seismic python -u scripts/measure_packing_multipole_order.py
    ... --one-sphere   prints the one-sphere parts only and stores nothing
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF, obs_points  # noqa: E402
from measure_sphere_packing_vs_voxels import FILL, K_HAT, cell_fractions  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS, THETA  # noqa: E402

from cubic_scattering import sphere_cluster as sc  # noqa: E402
from cubic_scattering.effective_contrasts import MaterialContrast  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
KA = 2.0
MEDIA = {
    "standard (lambda, mu, rho)": MaterialContrast(CONTRAST.Dlambda, CONTRAST.Dmu, CONTRAST.Drho),
    "shear modulus unchanged (lambda, rho)": MaterialContrast(CONTRAST.Dlambda, 0.0, CONTRAST.Drho),
    "shear modulus alone (mu)": MaterialContrast(0.0, CONTRAST.Dmu, 0.0),
}
ORDER_MAX = 4


def directions(count: int = 200) -> np.ndarray:
    """Directions spread over the sphere (a Fibonacci spiral), none on the polar axis."""
    i = np.arange(count) + 0.5
    cos_t = 1.0 - 2.0 * i / count
    phi = np.pi * (1.0 + 5.0**0.5) * i
    sin_t = np.sqrt(1.0 - cos_t**2)
    return np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], -1)


def amplitude(sol: sc.ClusterSolution, d: np.ndarray) -> float:
    """The largest length of the far-field vector, P or S, over the directions."""
    a_p, a_s = sc.far_field(sol, d)
    return float(max(np.linalg.norm(a_p, axis=1).max(), np.linalg.norm(a_s, axis=1).max()))


def first_order_check(omega: float, k_p: float, k_s: float) -> dict:
    """The first-order far field of a small body, against one small sphere of very weak contrast.

    With theta the angle from the incident P wave and V the volume, the term of first order in the
    contrast gives, for the outgoing P wave along r^ and the outgoing S wave along theta^,

        A_P = c (k_P^2 V / 4 pi) [ Drho/rho cos(theta) - Dlambda/(lambda+2mu) - 2 Dmu/(lambda+2mu) cos^2 ],
        A_S = c (k_S^2 V / 4 pi) [ Drho/rho sin(theta) - (beta/alpha) Dmu/mu sin(2 theta) ],

    with c a constant of modulus one fixed by the conventions. The sphere has k_S b = 0.01 and one
    thousandth of the standard contrast. The measured amplitudes are fitted by least squares to
    (1, cos, cos^2) and to (sin, sin 2 theta), and the fitted numbers, divided by k^2 V / 4 pi, are set
    against the brackets.
    """
    weak = 1e-3
    con = MaterialContrast(weak * CONTRAST.Dlambda, weak * CONTRAST.Dmu, weak * CONTRAST.Drho)
    b = 0.01 / k_s
    volume = 4.0 * np.pi * b**3 / 3.0
    block = sc.tmatrix_block(omega, b, REF, con, ORDER_MAX)
    sol = sc.solve_cluster(np.zeros((1, 3)), block[None], k_p, k_s, ORDER_MAX, "P", K_HAT)
    d = directions()
    cos_t = d @ K_HAT
    sin_t = np.sqrt(1.0 - cos_t**2)
    theta_hat = (d * cos_t[:, None] - K_HAT[None, :]) / sin_t[:, None]
    a_p, a_s = sc.far_field(sol, d)
    rad = np.einsum("ij,ij->i", a_p, d) / (k_p**2 * volume / (4.0 * np.pi))
    tan = np.einsum("ij,ij->i", a_s, theta_hat) / (k_s**2 * volume / (4.0 * np.pi))
    basis_p = np.stack([np.ones_like(cos_t), cos_t, cos_t**2], 1)
    basis_s = np.stack([sin_t, 2.0 * sin_t * cos_t], 1)
    fit_p, *_ = np.linalg.lstsq(basis_p.astype(complex), rad, rcond=None)
    fit_s, *_ = np.linalg.lstsq(basis_s.astype(complex), tan, rcond=None)
    mu = REF.rho * REF.beta**2
    m_mod = REF.rho * REF.alpha**2
    want_p = np.array([-con.Dlambda / m_mod, con.Drho / REF.rho, -2.0 * con.Dmu / m_mod])
    want_s = np.array([con.Drho / REF.rho, -(REF.beta / REF.alpha) * con.Dmu / mu])
    out = {
        "ks_b": 0.01,
        "contrast_scale": weak,
        "p_fit_over_bracket": [[z.real, z.imag] for z in fit_p / want_p],
        "s_fit_over_bracket": [[z.real, z.imag] for z in fit_s / want_s],
        "p_fit_residual": float(np.abs(basis_p @ fit_p - rad).max() / np.abs(rad).max()),
        "s_fit_residual": float(np.abs(basis_s @ fit_s - tan).max() / np.abs(tan).max()),
        "s_off_plane": float(
            np.abs(np.einsum("ij,ij->i", a_s, np.cross(d, theta_hat))).max()
            / np.linalg.norm(a_s, axis=1).max()
        ),
    }
    print("\nfirst-order formula against a small weak sphere: fitted number / bracket")
    print(
        "   P (1, cos, cos^2):",
        "  ".join(f"{z:.5f}" for z in fit_p / want_p),
        f"; residual {out['p_fit_residual']:.1e}",
    )
    print(
        "   S (sin, sin 2theta):",
        "  ".join(f"{z:.5f}" for z in fit_s / want_s),
        f"; residual {out['s_fit_residual']:.1e}",
    )
    print(f"   S component out of the plane of scattering: {out['s_off_plane']:.1e}")
    return out


def one_sphere(omega: float, k_p: float, k_s: float) -> list[dict]:
    d = directions()
    idx = sc.multipole_index(ORDER_MAX)
    rows = []
    for name, con in MEDIA.items():
        by_radius = []
        for ksb in (0.5, 0.25, 0.125):
            block = sc.tmatrix_block(omega, ksb / k_s, REF, con, ORDER_MAX)
            sol = sc.solve_cluster(np.zeros((1, 3)), block[None], k_p, k_s, ORDER_MAX, "P", K_HAT)
            whole = amplitude(sol, d)
            parts = []
            for n in range(ORDER_MAX + 1):
                only = np.array(
                    [[c if k[1] == n else 0.0 for k, c in zip(idx, sol.scattered[0], strict=True)]]
                )
                part = sc.ClusterSolution(sol.centres, only, sol.excitation, ORDER_MAX, k_p, k_s)
                parts.append(amplitude(part, d))
            by_radius.append({"ks_b": ksb, "whole": whole, "by_order": parts})
        exponents = [
            float(np.log2(by_radius[1]["by_order"][n] / by_radius[2]["by_order"][n]))
            if by_radius[2]["by_order"][n] > 0
            else None
            for n in range(ORDER_MAX + 1)
        ]
        rows.append({"medium": name, "radii": by_radius, "exponent_in_b": exponents})
        print(f"\n{name}: share of the far-field amplitude by order n = 0..{ORDER_MAX}")
        for r in by_radius:
            shares = "  ".join(f"{p / r['whole']:.2e}" for p in r["by_order"])
            print(f"   k_S b = {r['ks_b']:5.3f}: {shares}")
        print(
            "   exponent in b (0.25 to 0.125): "
            + "  ".join("  none  " if e is None else f"{e:8.2f}" for e in exponents)
        )
    return rows


def packing(omega: float, k_p: float, k_s: float) -> list[dict]:
    pts = obs_points(5e8 * RADIUS, THETA)
    rows = []
    for name, con in MEDIA.items():
        big = sc.tmatrix_block(omega, RADIUS, REF, con, 10)
        one = sc.solve_cluster(np.zeros((1, 3)), big[None], k_p, k_s, 10, "P", K_HAT)
        exact = sc.scattered_field(one, pts)
        peak = float(np.abs(exact).max())
        print(f"\n{name}: error of the packing at order 1, order 2, by cells across")
        for n in (4, 6, 8):
            d = 2.0 * RADIUS / n
            centres, frac = cell_fractions(n)
            keep = frac > 0.0
            errs = {}
            for nmax in (1, 2):
                known: dict[float, np.ndarray] = {}
                blocks = np.empty((int(keep.sum()),) + (len(sc.multipole_index(nmax)),) * 2, dtype=complex)
                for i, f in enumerate(frac[keep] / FILL):
                    key = round(float(f), 12)
                    if key not in known:
                        known[key] = sc.tmatrix_block(
                            omega,
                            d / 2.0,
                            REF,
                            MaterialContrast(f * con.Dlambda, f * con.Dmu, f * con.Drho),
                            nmax,
                        )
                    blocks[i] = known[key]
                coupler = sc.PairCoupler(k_p, k_s, nmax, min_distance=d)
                sol = sc.solve_cluster(centres[keep], blocks, k_p, k_s, nmax, "P", K_HAT, coupler=coupler)
                errs[nmax] = float(np.abs(sc.scattered_field(sol, pts) - exact).max() / peak)
            rows.append({"medium": name, "n": n, "error_order_1": errs[1], "error_order_2": errs[2]})
            print(f"   {n}: {errs[1]:.3e}  {errs[2]:.3e}", flush=True)
    return rows


def main() -> int:
    omega = KA * REF.beta / RADIUS
    k_p, k_s = omega / REF.alpha, omega / REF.beta
    check = first_order_check(omega, k_p, k_s)
    single = one_sphere(omega, k_p, k_s)
    if "--one-sphere" in sys.argv:
        return 0
    packed = packing(omega, k_p, k_s)
    OUT.write_text(
        json.dumps({"ka_s": KA, "first_order": check, "one_sphere": single, "packing": packed}, indent=1)
    )
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
