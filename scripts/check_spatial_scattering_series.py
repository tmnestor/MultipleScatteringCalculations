#!/usr/bin/env python3
"""The scattering series of an elastic body in space: what is scattered twice at one point, and which parameter holds it.

The note ``LatexPDFs/notes/spatial_scattering_series`` carries the Error paper's ``app:borndefect`` (the layer, one lateral
wavenumber) to a body in three dimensions. The strain that a strain source scatters has the kernel

    K(x) = -P0 delta(x) + (principal value of a kernel in 1 / r^3) + (waves, 1 / r and weaker),

P0 the mean over directions of the static multiplier Gamma(xi) (a small sphere cut out round the source). Checks:

  [1] P0 by quadrature over directions against its closed form; for a contrast of lambda alone the multiplier does
      not depend on the direction, so there is no 1 / r^3 part;
  [2] the static kernel in space (``graded_voxel.kernel``): its mean over a sphere vanishes, and it falls as 1 / r^3;
  [3] the exact elastic sphere: the second derivative of its far field with respect to each modulus, and to the
      parameters 1 / (kappa + 4 mu0 / 3) and 1 / (mu + zeta0) that absorb P0; and its field at a finite contrast against
      the first-order term;
  [4] smooth spheroids from a ball to a flat disc, in the static limit: how much of the second-order term is left with
      the ball's parameters, and with the layer's compliance;
  [5] the same spheroids added up in space, by the distance between the two scattering points: the point term and the
      1 / r^3 part must give the total of [4], which was found from the wavenumbers alone.

Run:  PYTHONPATH=. python scripts/check_spatial_scattering_series.py
Writes scripts/check_spatial_scattering_series.json.  SI units; e^{-i omega t}.
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray

from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel.kernel import kernel_9x9
from cubic_scattering.sphere_scattering import compute_elastic_mie, mie_far_field

OUT = Path(__file__).with_suffix(".json")
REF = ReferenceMedium(5000.0, 3000.0, 2500.0)
MU0, KAPPA0 = REF.mu, REF.lam + 2.0 * REF.mu / 3.0
MP = KAPPA0 + 4.0 * MU0 / 3.0
ZETA0 = MU0 * (9.0 * KAPPA0 + 8.0 * MU0) / (6.0 * (KAPPA0 + 2.0 * MU0))
KA = (0.05, 0.1, 0.2, 0.4)
STEP = 0.02
ASPECTS = (1.0, 0.5, 0.2, 0.1, 0.01, 0.001)
EYE = np.eye(3)


def gamma(xi: NDArray) -> NDArray:
    """The static strain multiplier Gamma_ijkl for unit vectors xi (N, 3): strain = -Gamma : stress of the source."""
    x4 = np.einsum("ni,nj,nk,nl->nijkl", xi, xi, xi, xi)
    a = np.einsum("ik,nj,nl->nijkl", EYE, xi, xi)
    sym = (a + a.transpose(0, 2, 1, 3, 4) + a.transpose(0, 1, 2, 4, 3) + a.transpose(0, 2, 1, 4, 3)) / 4.0
    return (sym - x4) / MU0 + x4 / MP


def isotropic(bulk: float, shear: float) -> NDArray:
    """bulk J + shear K, the projectors on the mean and on the deviator."""
    j = np.einsum("ij,kl->ijkl", EYE, EYE) / 3.0
    one = (np.einsum("ik,jl->ijkl", EYE, EYE) + np.einsum("il,jk->ijkl", EYE, EYE)) / 2.0
    return bulk * j + shear * (one - j)


def directions(n: int = 12) -> tuple[NDArray, NDArray]:
    """Unit vectors and weights of the mean over the sphere (exact to degree 2 n - 1)."""
    u, w = leggauss(n)
    phi = 2 * np.pi * np.arange(2 * n) / (2 * n)
    s = np.sqrt(1 - u**2)
    xi = np.stack(
        [np.repeat(u, 2 * n), np.outer(s, np.cos(phi)).ravel(), np.outer(s, np.sin(phi)).ravel()], axis=1
    )
    return xi, np.repeat(w, 2 * n) / (4 * n)


def local_tensor() -> dict:
    """[1] P0 against 1 / (3 kappa0 + 4 mu0) and 3 (kappa0 + 2 mu0) / (5 mu0 (3 kappa0 + 4 mu0)) = 1 / (2 (mu0 + zeta0))."""
    xi, w = directions()
    g = gamma(xi)
    mean = np.einsum("n,nijkl->ijkl", w, g)
    closed = isotropic(1.0 / (3.0 * MP), 1.0 / (2.0 * (MU0 + ZETA0)))
    pressure = np.einsum("nijkl,kl->nij", g, EYE)  # the strain of an isotropic source: xi xi / M_P
    trace = np.einsum("nii->n", pressure)
    return {
        "P0_against_closed_form": float(np.abs(mean - closed).max() / np.abs(closed).max()),
        "spread_over_directions_lambda": float(np.ptp(trace) * MP),
        "spread_over_directions_shear": float(np.ptp(np.einsum("nijij->n", g[:, :1, 1:2, :1, 1:2])) * MU0),
    }


def kernel_in_space() -> dict:
    """[2] The static strain kernel at a distance: its mean over directions, and its fall with distance."""
    xi, w = directions(16)
    near = kernel_9x9(xi, 1.0, REF, dynamic=False)[:, 3:, 3:]
    far = kernel_9x9(2.0 * xi, 1.0, REF, dynamic=False)[:, 3:, 3:]
    size = np.abs(near).max()
    dilatation = near[:, :3, :3].sum(axis=(1, 2))  # the dilatation of an isotropic source, away from it
    return {
        "mean_over_directions": float(np.abs(np.einsum("n,nij->ij", w, near)).max() / size),
        "ratio_at_twice_the_distance_times_8": float(np.abs(far).max() / size * 8.0),
        "dilatation_of_an_isotropic_source": float(np.abs(dilatation).max() / size),
    }


def far_field(ka: float, kappa: float = 1.0, mu: float = 1.0, rho: float = 1.0) -> NDArray:
    """The exact sphere's P and SV far field at seven angles for incident P and SV, its medium as ratios to the
    background's; ka is k_S a."""
    dk, dm = KAPPA0 * (kappa - 1.0), MU0 * (mu - 1.0)
    contrast = MaterialContrast(dk - 2.0 * dm / 3.0, dm, REF.rho * (rho - 1.0))
    mie = compute_elastic_mie(ka * REF.beta, 1.0, REF, contrast, n_max=6)
    theta = np.linspace(0.3, 2.9, 7)
    return np.concatenate([f for wave in ("P", "SV") for f in mie_far_field(mie, theta, wave)[:2]])


#: parameter -> (which modulus, its ratio to the background's when the parameter is changed by the fraction s), every one
#: with the same first derivative as the modulus
H_K, H_M = 4.0 * MU0 / 3.0 / KAPPA0, ZETA0 / MU0
PARAMETERS = {
    "kappa": ("kappa", lambda s: 1.0 + s),
    "1/kappa": ("kappa", lambda s: 1.0 / (1.0 + s)),
    "1/(kappa + 4 mu0/3)": ("kappa", lambda s: (1.0 + H_K) / (1.0 + s / (1.0 + H_K)) - H_K),
    "mu": ("mu", lambda s: 1.0 + s),
    "1/mu": ("mu", lambda s: 1.0 / (1.0 + s)),
    "1/(mu + zeta0)": ("mu", lambda s: (1.0 + H_M) / (1.0 + s / (1.0 + H_M)) - H_M),
    "rho": ("rho", lambda s: 1.0 + s),
}


def sphere_derivatives() -> dict:
    """[3] The size of the second derivative over that of the first, for each parameter and k_S a."""
    out = {}
    for name, (which, ratio) in PARAMETERS.items():
        row = []
        for ka in KA:
            u = {m: far_field(ka, **{which: ratio(m * STEP)}) for m in (-2, -1, 0, 1, 2)}
            first = (8 * (u[1] - u[-1]) - (u[2] - u[-2])) / (12 * STEP)
            second = (16 * (u[1] + u[-1]) - (u[2] + u[-2]) - 30 * u[0]) / (12 * STEP**2)
            row.append(float(np.linalg.norm(second) / np.linalg.norm(first)))
        out[name] = row
    return out


def sphere_finite() -> list[dict]:
    """[3] The first-order term against the exact field at a finite contrast, linear in the modulus or the parameter."""
    rows = []
    for which, h in (("kappa", H_K), ("mu", H_M)):
        for ratio in (0.5, 1.5, 3.0):
            for ka in KA[:3]:
                exact, t = far_field(ka, **{which: ratio}), 1e-5
                slope = (far_field(ka, **{which: 1 + t}) - far_field(ka, **{which: 1 - t})) / (2 * t)
                modulus = slope * (ratio - 1.0)
                new = modulus * (1.0 + h) / (ratio + h)
                size = np.linalg.norm(exact)
                rows.append(
                    {
                        "parameter": which,
                        "ratio": ratio,
                        "k_S a": ka,
                        "linear_in_the_modulus": float(np.linalg.norm(modulus - exact) / size),
                        "linear_in_the_new_parameter": float(np.linalg.norm(new - exact) / size),
                    }
                )
    return rows


def spheroids() -> list[dict]:
    """[4] f = exp(-(z / c)^2 - (x^2 + y^2) / a^2), a compression along z in and out, static limit.

    The second-order term is -int |f^|^2 e : dC : Gamma(xi) : dC : e. A parameter that absorbs a local tensor P leaves the
    same integral of Gamma - P. The weight of a direction with xi_z = u is (a^2 (1 - u^2) + c^2 u^2)^(-3/2).
    """
    plane = np.array([[1.0, 0.0, 0.0]])  # the layer: every wavenumber along z
    ball = isotropic(1.0 / (3.0 * MP), 1.0 / (2.0 * (MU0 + ZETA0)))
    strain = np.outer([1.0, 0, 0], [1.0, 0, 0])
    x, wx = leggauss(400)
    rows = []
    for c in ASPECTS:
        # nodes gathered where the weight is: tan of the angle from z scaled by the aspect
        t = np.pi / 4 * (x + 1)
        angle = np.arctan2(c * np.sin(t), np.cos(t))
        jac = c / (np.cos(t) ** 2 + (c * np.sin(t)) ** 2)
        u = np.cos(angle)
        weight = wx * jac * np.sin(angle) * ((1 - u**2) + (c * u) ** 2) ** -1.5
        weight /= weight.sum()
        xi = np.stack([u, np.sin(angle), 0 * u], axis=1)
        g = gamma(xi)
        row = {"aspect": c}
        for name, dc in (("lambda", isotropic(3.0, 0.0)), ("mu", isotropic(0.0, 2.0))):
            s = np.einsum("ijkl,kl->ij", dc, strain)
            total = float(weight @ np.einsum("nijkl,ij,kl->n", g, s, s))
            of_ball = float(np.einsum("ijkl,ij,kl", ball, s, s))
            of_layer = float(np.einsum("nijkl,ij,kl->n", gamma(plane), s, s)[0])
            row[name] = {
                "total": total,
                "left_by_the_balls": (total - of_ball) / total,
                "left_by_the_layers": (total - of_layer) / total,
            }
        rows.append(row)
    return rows


def by_separation() -> list[dict]:
    """[5] The second-order term of a shear contrast from pairs of points closer than R (in units of a), over the total.

    With C(r) = exp(-(z / c)^2 / 2 - (x^2 + y^2) / (2 a^2)) the autocorrelation of f over its value at 0, the total is
    s : P0 : s - int C(r) s : K(r) : s dV, s the source stress and K the kernel of ``graded_voxel.kernel`` away from the source.
    """
    u, wu = leggauss(400)
    reach = np.array([0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0])
    # a rule in log r on every interval between the distances reported, so that each share is an integral up to it
    t, wt = leggauss(40)
    ends = np.log(np.concatenate([[1e-7, 1e-4], reach, [20.0]]))
    half = np.diff(ends) / 2
    r = np.exp(ends[:-1, None] + half[:, None] * (t + 1)).ravel()
    dr = (half[:, None] * wt).ravel()  # dr / r
    xi = np.stack([u, np.sqrt(1 - u**2), 0 * u], axis=1)
    # mu alone varies, kappa fixed, as in [4]: the source is the deviator s = 2 (e_z e_z - I / 3)
    s = 2.0 * np.array([2.0, -1.0, -1.0]) / 3.0
    k = np.einsum("i,nij,j->n", s, kernel_9x9(xi, 1.0, REF, dynamic=False)[:, 3:6, 3:6].real, s)
    point = float(s @ s) / (2.0 * (MU0 + ZETA0))
    fourier = {row["aspect"]: row["mu"]["total"] for row in spheroids()}
    rows = []
    for c in ASPECTS[:4]:
        corr = np.exp(-(r[:, None] ** 2) * ((u / c) ** 2 + 1 - u**2) / 2)
        shell = -2 * np.pi * dr * (corr @ (wu * k))
        total = point + float(shell.sum())
        rows.append(
            {
                "aspect": c,
                "point_share": point / total,
                "reach": reach.tolist(),
                "share_within_reach": [float((point + shell[r < x].sum()) / total) for x in reach],
                "against_the_wavenumbers": abs(total / fourier[c] - 1.0),
            }
        )
    return rows


def main() -> None:
    """Run the five checks and store them."""
    record = {
        "background": {"alpha": REF.alpha, "beta": REF.beta, "rho": REF.rho},
        "zeta0_over_mu0": ZETA0 / MU0,
        "local_tensor": local_tensor(),
        "kernel_in_space": kernel_in_space(),
        "k_S a": KA,
        "second_over_first_derivative": sphere_derivatives(),
        "finite_contrast": sphere_finite(),
        "spheroids": spheroids(),
        "by_separation": by_separation(),
    }
    for key in ("local_tensor", "kernel_in_space"):
        for name, value in record[key].items():  # type: ignore[attr-defined]
            print(f"{name:42s} {value:.3g}")
    print("second over first derivative, k_S a =", KA)
    for name, row in record["second_over_first_derivative"].items():  # type: ignore[attr-defined]
        print(f"  {name:22s}", "  ".join(f"{v:.2e}" for v in row))
    for r in record["finite_contrast"]:  # type: ignore[attr-defined]
        print(" ", {k: (f"{v:.2e}" if k.startswith("linear") else v) for k, v in r.items()})
    for r in record["spheroids"]:  # type: ignore[attr-defined]
        print(" ", r["aspect"], {n: {k: f"{v:.3g}" for k, v in r[n].items()} for n in ("lambda", "mu")})
    for r in record["by_separation"]:  # type: ignore[attr-defined]
        print(
            f"  aspect {r['aspect']}: point {r['point_share']:.4f}, within reach",
            [round(v, 4) for v in r["share_within_reach"]],
            f"against wavenumbers {r['against_the_wavenumbers']:.1e}",
        )
    OUT.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
