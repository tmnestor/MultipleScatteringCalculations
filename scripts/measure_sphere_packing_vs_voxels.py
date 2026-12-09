"""A packing of small spheres against cubic voxels, on the sharp uniform sphere with its exact solution.

THE QUESTION.  A cubic voxel fills space, but its unknowns (displacement and strain, as polynomials) do
not follow a jump of the medium. A small sphere satisfies the conditions on its own surface exactly, at
any contrast, through its Mie T-matrix, but spheres do not fill space. Which converges better to the
exact solution of a large sphere, at equal unknowns?

THE BODY AND THE MEASURE are those of ``measure_two_term_fft.py --shape=sharp``: the uniform sphere of
radius a = 10 m in the standard background, an incident P wave along the first axis, the scattered
displacement at nine angles in the plane of the first two axes at 5e8 radii, and

    error = largest |scheme - exact| over the nine points and three components / peak of the exact field.

THE PACKING.  ``--packing=sc`` (the default): the cube [-a, a]^3 is divided into n^3 cells of side
d = 2a / n, as for the voxels, and each cell that the body reaches holds one sphere of radius d / 2 at
its centre: touching spheres on a simple cubic lattice, which fill pi / 6 = 0.5236 of space.
``--packing=fcc``: close packing. The spheres are on a face-centred cubic lattice whose cubic cell has the
side c = 2a / n and holds four of them, of radius c / (2 root 2), each touching twelve others; they fill
pi / (3 root 2) = 0.7405 of space. The cell of a sphere is then the region nearer to its centre than to
any other (a rhombic dodecahedron of volume c^3 / 4), and the fraction of it inside the body is counted
on a fine grid of points (``fcc_sites``). In the rules below pi / 6 stands for the fill of the packing.
The contrast of a sphere is the body's, multiplied by a number that restores the volume:

    --rule=fraction : (fraction of the cell's volume inside the body) / (pi / 6), in every cell the body
                      reaches. The first-order response then has the body's volume exactly, as the
                      voxels' volume fractions give it.
    --rule=inside   : 1 / (pi / 6) in every cell whose centre is inside the body, and no sphere elsewhere:
                      a staircase.
    --rule=maxwell  : the sphere that responds to a uniform field as its whole cell would. A small sphere
                      whose bulk modulus exceeds the background's by x responds as its volume times
                      x / (1 + x / A_K), with A_K = K + 4 mu / 3, and likewise in shear with
                      A_mu = 5 mu (3 K + 4 mu) / (6 (K + 2 mu)): the sphere's own field is reduced by its own
                      stiffness. The rule gives the sphere, of pi / 6 of the cell's volume, the same response
                      as a sphere of the whole cell's volume holding the cell's mean contrast D:

                          (pi / 6) x / (1 + x / A) = D / (1 + D / A),   so   x = D / (pi/6 - D (1 - pi/6) / A),

                      for the bulk and the shear modulus separately; the density, which has no such
                      reduction, is divided by pi / 6. At first order in the contrast it is --rule=fraction.
                      It has no solution once D reaches A (pi/6) / (1 - pi/6) = 1.10 A: a rigid sphere of
                      half the cell's volume responds less than the cell would. ``eshelby_check`` tests
                      A_K and A_mu against the T-matrix of a small sphere at the full contrast.
    --rule=cubic    : --rule=maxwell with the lattice taken into account in shear. The spheres of the
                      neighbouring cells act on a sphere through the strain of their stress sources, and on
                      a cubic lattice the sum of that strain over the neighbours does not vanish as the
                      sum of dipole fields does: its part of angular order 4 survives, and it is of
                      opposite sign for a shear along the axes of the lattice (xx - yy, the two-dimensional
                      channel E) and a shear across them (xy, the three-dimensional channel T), in the
                      ratio 3 to -2, and nil for a compression. See ``lattice_shift``. A lattice of
                      isotropic spheres is therefore a cubic medium, with one shear modulus too many for
                      the sphere's one. The rule gives the quadrupole response of the scatterer two
                      values: on the E components that of a sphere with shear excess x_E and on the T
                      components that of one with x_T, each from

                          (pi / 6) x / (1 + x / A_mu) = D / (1 + D / A_c),   1 / A_c = 1 / A_mu + shift_c,

                      so that the lattice responds as the isotropic cell would. The scatterer is then no
                      longer a sphere of any isotropic material. ``--cubic-scale`` multiplies the shifts
                      (1 is the derived value, 0 is --rule=maxwell).

``--medium=noshear`` leaves the shear modulus at the background's and ``--medium=shear`` changes the shear
modulus alone; for these the exact field is the large sphere's own, as a cluster of one sphere at order 10.

Each sphere carries the multipoles L, M, N to order n_max (10, 25 and 46 unknowns at n_max = 1, 2, 3),
and the spheres are coupled exactly at that order (``cubic_scattering.sphere_cluster``), by a dense solve.
``uncoupled`` is the same spheres each scattering the incident wave alone.

A CHECK FIRST: the large sphere itself, as a cluster of one sphere at order 10, against the exact
reference, which fixes the frame and the normalisation.

Run (seismic env):
    conda run -n seismic python -u scripts/measure_sphere_packing_vs_voxels.py 2 --across=2,3,4 --orders=1,2,3
    ... <k_S a> [--across=2,3,4] [--orders=1,2] [--scale=1.0] [--rule=fraction] [--medium=standard]
        [--cubic-scale=1.0] [--packing=sc] [--max-unknowns=20000]
    A grid and order with more unknowns than --max-unknowns is skipped and said to be: the solve is dense,
    in place, and needs 16 bytes times the square of the unknowns (6.4 GB at 20 000).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF, obs_points  # noqa: E402
from measure_graded_voxel_resolution import exact_field  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS, THETA  # noqa: E402

from cubic_scattering import sphere_cluster as sc  # noqa: E402
from cubic_scattering.effective_contrasts import MaterialContrast  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
K_HAT = np.array([1.0, 0.0, 0.0])
FILL = np.pi / 6.0
#: per packing: the fill, the lattice sites of one cubic cell (in units of its side), the square of the
#: sphere's radius and the volume of a sphere's cell (in the same units)
PACKINGS = {
    "sc": {"fill": np.pi / 6.0, "basis": ((0.0, 0.0, 0.0),), "radius2": 0.25, "cell": 1.0},
    "fcc": {
        "fill": np.pi / (3.0 * np.sqrt(2.0)),
        "basis": ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)),
        "radius2": 0.125,
        "cell": 0.25,
    },
}
FCC_SAMPLES_ACROSS = 288
RULES = ("fraction", "inside", "maxwell", "cubic")
MEDIA = ("standard", "noshear", "shear")
LATTICE_REACH = 80


def lattice_shift(packing: str = "sc") -> dict:
    """The strain that the stress sources of a simple cubic lattice leave at one of its sites, beyond
    what a continuum would: the shifts of 1 / A_mu in the two shear channels.

    A sphere of radius b that carries a uniform stress source tau (a stress, times its volume V) has
    outside itself the static displacement u_i = V d_l [G_ik + (b^2 / 5) c0 d_i d_k (1 / r)] tau_kl, with
    G_ik = c0 [(3 - 4 nu) delta_ik / r + x_i x_k / r^3] and c0 = 1 / (16 pi mu (1 - nu)); the second term is
    the sphere's finite size (the potential of a ball of the biharmonic r is V (r + b^2 / (5 r))). Averaged
    over a second sphere of the same radius the size term doubles. Summed over the sites R != 0 of the
    lattice inside a large sphere, only the part of angular order 4 of the strain survives:

        strain_ij = c0 [15 s3 / d^3 - 42 b^2 s5 / d^5] T_ijkl (V tau_kl),
        T_ijkl = delta_ijkl - (delta_ij delta_kl + delta_ik delta_jl + delta_il delta_jk) / 5,

    with s3 = (5 / 6) sum (x^4 + y^4 + z^4 - 3 R^4 / 5) / R^7 and s5 the same with R^9, in units of the
    spacing d. T gives 0 on a compression, 3 / 5 on a shear of the kind xx - yy and -2 / 5 on one of the
    kind xy. The first sum converges conditionally and is taken over a ball, as the argument requires
    (over a cube it is 1.614, over a ball 1.868). With b = d / 2 and the source a stress 2 D strain per
    unit volume of the cell, the shift of 1 / A_mu is 2 c0 (15 s3 - 10.5 s5) times 3 / 5 or -2 / 5.
    For another lattice the sums run over its sites, in units of the side of its cubic cell, and the
    bracket is (15 s3 - 42 (b / side)^2 s5) times the volume of a sphere's cell over side^3.
    """
    spec = PACKINGS[packing]
    n = LATTICE_REACH
    ax = np.arange(-n, n + 1, dtype=float)
    s3 = s5 = 0.0
    for ox, oy, oz in spec["basis"]:
        x, y, z = np.meshgrid(ax + ox, ax + oy, ax + oz, indexing="ij", sparse=True)
        r2 = x * x + y * y + z * z
        num = x**4 + y**4 + z**4 - 0.6 * r2 * r2
        ball = (r2 <= n * n) & (r2 > 1e-12)
        s3 += float(5.0 / 6.0 * (num[ball] / r2[ball] ** 3.5).sum())
        s5 += float(5.0 / 6.0 * (num[ball] / r2[ball] ** 4.5).sum())
    mu = REF.rho * REF.beta**2
    nu = (REF.alpha**2 - 2.0 * REF.beta**2) / (2.0 * (REF.alpha**2 - REF.beta**2))
    kappa = (15.0 * s3 - 42.0 * spec["radius2"] * s5) * spec["cell"] / (16.0 * np.pi * mu * (1.0 - nu))
    return {"s3": s3, "s5": s5, "kappa": kappa, "shift_e": 1.2 * kappa, "shift_t": -0.8 * kappa}


def shear_projector(nmax: int) -> np.ndarray:
    """The projector onto the quadrupole components of the kind xy, xz, yz (the channel T), in the
    index of ``sphere_cluster.multipole_index``: m = +-1, and (m = 2) - (m = -2) over root two."""
    idx = sc.multipole_index(nmax)
    pos = {k: i for i, k in enumerate(idx)}
    q = np.zeros((len(idx), len(idx)))
    for fam in ("L", "M", "N"):
        if (fam, 2, 0) not in pos:
            continue
        for m in (-1, 1):
            q[pos[fam, 2, m], pos[fam, 2, m]] = 1.0
        lo, hi = pos[fam, 2, -2], pos[fam, 2, 2]
        q[lo, lo] = q[hi, hi] = 0.5
        q[lo, hi] = q[hi, lo] = -0.5
    return q


def response_moduli() -> tuple[float, float]:
    """A_K and A_mu of the background: a small sphere with a modulus raised by x responds to a uniform
    field as its volume times x / (1 + x / A)."""
    mu = REF.rho * REF.beta**2
    bulk = REF.rho * REF.alpha**2 - 4.0 * mu / 3.0
    return bulk + 4.0 * mu / 3.0, 5.0 * mu * (3.0 * bulk + 4.0 * mu) / (6.0 * (bulk + 2.0 * mu))


def sphere_contrast(
    rule: str,
    frac: float,
    body: MaterialContrast,
    shifts: tuple[float, float] = (0.0, 0.0),
    fill: float = FILL,
) -> tuple[MaterialContrast, MaterialContrast, MaterialContrast] | None:
    """The contrast of the sphere in a cell of which ``frac`` lies inside the body, three times over:
    the sphere of the rule without the lattice, and the spheres whose quadrupole response the channels
    E and T take under ``--rule=cubic`` (all three the same under the other rules). None when the rule
    has no sphere for that cell.

    Args:
        rule: One of RULES.
        frac: The fraction of the cell's volume inside the body.
        body: The contrast of the body.
        shifts: The shifts of 1 / A_mu in the channels E and T.
        fill: The fraction of space the spheres fill.
    """
    if rule in ("fraction", "inside"):
        f = frac / fill
        con = MaterialContrast(f * body.Dlambda, f * body.Dmu, f * body.Drho)
        return con, con, con
    a_k, a_mu = response_moduli()
    mean_k = frac * (body.Dlambda + 2.0 * body.Dmu / 3.0)
    mean_mu = frac * body.Dmu
    excess = []
    for mean, a_cell, a_sphere in (
        (mean_k, a_k, a_k),
        (mean_mu, a_mu, a_mu),
        (mean_mu, 1.0 / (1.0 / a_mu + shifts[0]), a_mu),
        (mean_mu, 1.0 / (1.0 / a_mu + shifts[1]), a_mu),
    ):
        response = mean / (1.0 + mean / a_cell)
        denominator = fill - response / a_sphere
        if denominator <= 0.0:
            return None
        excess.append(response / denominator)
    x_k = excess[0]
    rho = frac * body.Drho / fill
    return tuple(MaterialContrast(x_k - 2.0 * x / 3.0, x, rho) for x in excess[1:])  # type: ignore[return-value]


def scatterer_block(
    omega: float,
    radius: float,
    cons: tuple[MaterialContrast, MaterialContrast, MaterialContrast],
    nmax: int,
) -> np.ndarray:
    """The T-matrix of the scatterer of a cell: a sphere's, with the quadrupole rows of the channel E
    taken from the second sphere and those of the channel T from the third."""
    block = sc.tmatrix_block(omega, radius, REF, cons[0], nmax)
    if nmax < 2 or (cons[1] == cons[0] and cons[2] == cons[0]):
        return block
    t_e = sc.tmatrix_block(omega, radius, REF, cons[1], nmax)
    t_t = sc.tmatrix_block(omega, radius, REF, cons[2], nmax)
    two = np.array([k[1] == 2 for k in sc.multipole_index(nmax)])
    sel = np.ix_(two, two)
    q = shear_projector(nmax)[sel]
    block[sel] = t_e[sel] + q @ (t_t[sel] - t_e[sel])
    return block


def eshelby_check(omega: float, k_p: float, k_s: float, body: MaterialContrast) -> dict:
    """A_K and A_mu against the T-matrix: a sphere with k_S b = 0.01 at the body's full contrast.

    Its P far field in 40 directions is fitted to (1, cos, cos^2) and the three fitted numbers, over
    k_P^2 V / 4 pi, are set against -Dlambda* / M, Drho / rho and -2 Dmu* / M, with the starred contrasts
    those reduced by 1 / (1 + x / A) in the bulk and in the shear modulus.
    """
    a_k, a_mu = response_moduli()
    b = 0.01 / k_s
    volume = 4.0 * np.pi * b**3 / 3.0
    block = sc.tmatrix_block(omega, b, REF, body, 3)
    sol = sc.solve_cluster(np.zeros((1, 3)), block[None], k_p, k_s, 3, "P", K_HAT)
    theta = np.linspace(0.2, np.pi - 0.2, 40)
    d = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], -1)
    a_p, _ = sc.far_field(sol, d)
    rad = np.einsum("ij,ij->i", a_p, d) / (k_p**2 * volume / (4.0 * np.pi))
    basis = np.stack([np.ones_like(theta), np.cos(theta), np.cos(theta) ** 2], 1).astype(complex)
    fit, *_ = np.linalg.lstsq(basis, rad, rcond=None)
    d_k = body.Dlambda + 2.0 * body.Dmu / 3.0
    k_star = d_k / (1.0 + d_k / a_k)
    mu_star = body.Dmu / (1.0 + body.Dmu / a_mu)
    m_mod = REF.rho * REF.alpha**2
    want = np.array([-(k_star - 2.0 * mu_star / 3.0) / m_mod, body.Drho / REF.rho, -2.0 * mu_star / m_mod])
    unreduced = np.array([-body.Dlambda / m_mod, body.Drho / REF.rho, -2.0 * body.Dmu / m_mod])
    return {
        "fit_over_reduced": [[z.real, z.imag] for z in fit / want],
        "fit_over_unreduced": [[z.real, z.imag] for z in fit / unreduced],
        "a_k": a_k,
        "a_mu": a_mu,
    }


def cell_fractions(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The centres of the n^3 cells and the fraction of each inside the body: exact along the third
    axis, a midpoint rule of 64 x 64 points across the other two."""
    d = 2.0 * RADIUS / n
    axis = -RADIUS + (np.arange(n) + 0.5) * d
    centres = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    mid = ((np.arange(64) + 0.5) / 32.0 - 1.0) * (d / 2.0)
    frac = np.empty(len(centres))
    for i, c in enumerate(centres):
        x, y = np.meshgrid(c[0] + mid, c[1] + mid, indexing="ij")
        half = np.sqrt(np.clip(RADIUS**2 - x**2 - y**2, 0.0, None))
        length = np.clip(np.minimum(c[2] + d / 2.0, half) - np.maximum(c[2] - d / 2.0, -half), 0.0, None)
        frac[i] = float(length.mean() / d)
    return centres, frac


def fcc_sites(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """The centres of the close-packed spheres whose cells reach the body, the fraction of each cell
    inside it, and the fraction of the body's volume that the count recovers before it is corrected.

    The cell of a sphere is the region nearer to its centre than to any other. Points of a fine grid
    (about ``FCC_SAMPLES_ACROSS`` across the diameter, an even number to the side of the cubic cell so that
    every whole cell holds the same count, and shifted off the planes of the lattice) that lie inside
    the body are given to the nearest centre; a cell's fraction is its count times the volume of a
    point over the volume of the cell, c^3 / 4. The fractions are then scaled together, by a number
    within a part in a thousand of one, so that their sum is the body's volume exactly.
    """
    c = 2.0 * RADIUS / n
    ax = -RADIUS + np.arange(-1, n + 2) * c
    corners = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    sites = np.concatenate([corners + c * np.array(o) for o in PACKINGS["fcc"]["basis"]])
    per_side = 2 * max(round(FCC_SAMPLES_ACROSS / (2 * n)), 8)  # even: every cell then holds the same count
    h = c / per_side
    shift = np.array([0.137, 0.291, -0.173]) * h
    g = -RADIUS + (np.arange(n * per_side) + 0.5) * h
    tree = cKDTree(sites)
    counts = np.zeros(len(sites))
    for gx in g:  # one plane of points at a time
        yy, zz = np.meshgrid(g + shift[1], g + shift[2], indexing="ij")
        pts = np.stack([np.full(yy.size, gx + shift[0]), yy.ravel(), zz.ravel()], -1)
        pts = pts[np.einsum("ij,ij->i", pts, pts) < RADIUS**2]
        if len(pts):
            counts += np.bincount(tree.query(pts)[1], minlength=len(sites))
    frac = counts * h**3 / (c**3 / 4.0)
    recovered = float(frac.sum() * (c**3 / 4.0) / (4.0 * np.pi * RADIUS**3 / 3.0))
    keep = frac > 0.0
    return sites[keep], np.minimum(frac[keep] / recovered, 1.0), recovered


def voxel_rows(ka: float, scale: float) -> dict[int, list[dict]]:
    """The stored voxel results on the same body: degree -> rows of (cells across, unknowns, error)."""
    out = {}
    suffix = "" if scale == 1.0 else f"_scale{scale:g}"
    for p in (0, 1, 2):
        path = ROOT / f"scripts/measure_two_term_fft_ka{ka:g}_core1_p{p}_sharp{suffix}.json"
        if path.exists():
            rows = json.loads(path.read_text())["rows"]
            out[p] = [{"n": r["n"], "unknowns": r["unknowns"], "error": r["error"]} for r in rows]
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    ka = float(args[0])
    ns = [int(v) for v in opts.get("across", "2,3,4").split(",") if v]
    orders = [int(v) for v in opts.get("orders", "1,2").split(",") if v]
    scale = float(opts.get("scale", "1.0"))
    rule = opts.get("rule", "fraction")
    if rule not in RULES:
        raise SystemExit(f"--rule={rule} is not one of {RULES}")
    medium = opts.get("medium", "standard")
    if medium not in MEDIA:
        raise SystemExit(f"--medium={medium} is not one of {MEDIA}")
    cubic_scale = float(opts.get("cubic-scale", "1.0"))
    packing = opts.get("packing", "sc")
    max_unknowns = int(opts.get("max-unknowns", "20000"))
    if packing not in PACKINGS:
        raise SystemExit(f"--packing={packing} is not one of {tuple(PACKINGS)}")
    if packing != "sc" and rule == "inside":
        raise SystemExit("--rule=inside is defined for --packing=sc only")
    fill = PACKINGS[packing]["fill"]
    omega = ka * REF.beta / RADIUS
    k_p, k_s = omega / REF.alpha, omega / REF.beta
    rf = 5e8 * RADIUS
    pts = obs_points(rf, THETA)
    body = MaterialContrast(
        0.0 if medium == "shear" else scale * CONTRAST.Dlambda,
        0.0 if medium == "noshear" else scale * CONTRAST.Dmu,
        0.0 if medium == "shear" else scale * CONTRAST.Drho,
    )
    big = sc.tmatrix_block(omega, RADIUS, REF, body, 10)
    one = sc.solve_cluster(np.zeros((1, 3)), big[None], k_p, k_s, 10, "P", K_HAT)
    frame = None
    if medium == "standard":
        exact = exact_field("s5", RADIUS, omega, scale, pts)
        peak = float(np.abs(exact).max())
        frame = float(np.abs(sc.scattered_field(one, pts) - exact).max() / peak)
        if frame > 1e-6:
            raise SystemExit("the cluster code and the exact reference disagree on the large sphere itself")
    else:
        exact = sc.scattered_field(one, pts)
        peak = float(np.abs(exact).max())
    print(
        f"sharp sphere, k_S a = {ka}, contrast x {scale}, medium = {medium}, packing = {packing}, rule = {rule}; the large sphere "
        f"as a cluster of one against the exact reference: {frame}",
        flush=True,
    )
    lattice = None
    shifts = (0.0, 0.0)
    if rule == "cubic":
        lattice = lattice_shift(packing)
        shifts = (cubic_scale * lattice["shift_e"], cubic_scale * lattice["shift_t"])
        a_mu = response_moduli()[1]
        print(
            f"lattice sums s3 = {lattice['s3']:.5f}, s5 = {lattice['s5']:.5f}; shifts of 1 / A_mu, as fractions "
            f"of it, x {cubic_scale:g}: E {shifts[0] * a_mu:+.4f}, T {shifts[1] * a_mu:+.4f}",
            flush=True,
        )

    suffix = (
        ("" if scale == 1.0 else f"_scale{scale:g}")
        + ("" if packing == "sc" else f"_{packing}")
        + ("" if medium == "standard" else f"_{medium}")
        + ("" if rule == "fraction" else f"_{rule}")
        + ("" if cubic_scale == 1.0 else f"_c{cubic_scale:g}")
    )
    out = ROOT / f"scripts/measure_sphere_packing_vs_voxels_ka{ka:g}{suffix}.json"
    check = None
    if rule in ("maxwell", "cubic") and medium == "standard":
        check = eshelby_check(omega, k_p, k_s, body)
        print(
            "a small sphere at the full contrast, fitted P coefficients over the reduced ones:",
            "  ".join(f"{complex(*z):.5f}" for z in check["fit_over_reduced"]),
            "; over the unreduced:",
            "  ".join(f"{complex(*z):.4f}" for z in check["fit_over_unreduced"]),
            flush=True,
        )
    rows = []
    print("   n  nmax | spheres unknowns | error | uncoupled error | k_S b | volume ratio | seconds")
    for n in ns:
        if packing == "fcc":
            side = 2.0 * RADIUS / n
            d = side / np.sqrt(2.0)  # the distance between touching centres
            centres, inside, recovered = fcc_sites(n)
            volume_ratio = float(inside.sum() * (side**3 / 4.0) / (4.0 * np.pi * RADIUS**3 / 3.0))
        else:
            d = 2.0 * RADIUS / n
            recovered = None
            centres, frac = cell_fractions(n)
            if rule == "inside":
                keep = np.linalg.norm(centres, axis=1) < RADIUS
                inside = np.ones(int(keep.sum()))
            else:
                keep = frac > 0.0
                inside = frac[keep]
            centres = centres[keep]
            volume_ratio = float(inside.sum() * d**3 / (4.0 * np.pi * RADIUS**3 / 3.0))
        contrasts: dict[float, tuple[MaterialContrast, MaterialContrast, MaterialContrast]] = {}
        for f in inside:
            key = round(float(f), 12)
            if key not in contrasts:
                con = sphere_contrast(rule, key, body, shifts, fill)
                if con is None:
                    a_k, a_mu = response_moduli()
                    raise SystemExit(
                        f"--rule={rule} has no sphere for a cell {key:.3f} inside the body at contrast x {scale:g}: "
                        f"its mean contrast of bulk modulus is {key * (body.Dlambda + 2 * body.Dmu / 3) / a_k:.3f} A_K "
                        f"and of shear modulus {key * body.Dmu / a_mu:.3f} A_mu, and the rule stops at "
                        f"{fill / (1 - fill):.3f}. Nothing was solved on {n} across."
                    )
                contrasts[key] = con
        full = contrasts[max(contrasts)]
        for nmax in orders:
            unknowns = len(centres) * len(sc.multipole_index(nmax))
            if unknowns > max_unknowns:
                print(
                    f"  {n:2d}  {nmax:4d} | {len(centres):6d} {unknowns:8d} | skipped: over --max-unknowns",
                    flush=True,
                )
                continue
            t0 = time.perf_counter()
            known: dict[float, np.ndarray] = {}
            blocks = np.empty((len(centres),) + (len(sc.multipole_index(nmax)),) * 2, dtype=complex)
            for i, f in enumerate(inside):
                key = round(float(f), 12)
                if key not in known:
                    known[key] = scatterer_block(omega, d / 2.0, contrasts[key], nmax)
                blocks[i] = known[key]
            coupler = sc.PairCoupler(k_p, k_s, nmax, min_distance=d)
            sol = sc.solve_cluster(centres, blocks, k_p, k_s, nmax, "P", K_HAT, coupler=coupler)
            alone = sc.solve_cluster(centres, blocks, k_p, k_s, nmax, "P", K_HAT, coupled=False)
            err = float(np.abs(sc.scattered_field(sol, pts) - exact).max() / peak)
            err_alone = float(np.abs(sc.scattered_field(alone, pts) - exact).max() / peak)
            row = {
                "n": n,
                "nmax": nmax,
                "spheres": len(centres),
                "unknowns": int(sol.scattered.size),
                "error": err,
                "uncoupled_error": err_alone,
                "ks_b": float(k_s * d / 2.0),
                "volume_ratio": volume_ratio,
                "volume_recovered_by_count": recovered,
                "full_cell_shear_excess": [float(c.Dmu) for c in full],
                "full_cell_lambda_excess": [float(c.Dlambda) for c in full],
                "seconds": time.perf_counter() - t0,
            }
            rows.append(row)
            print(
                f"  {n:2d}  {nmax:4d} | {row['spheres']:6d} {row['unknowns']:8d} | {err:.3e} | {err_alone:.3e} | "
                f"{row['ks_b']:.3f} | {volume_ratio:.6f} | {row['seconds']:.0f}",
                flush=True,
            )
            out.write_text(
                json.dumps(
                    {
                        "ka_s": ka,
                        "contrast_scale": scale,
                        "rule": rule,
                        "medium": medium,
                        "cubic_scale": cubic_scale,
                        "lattice": lattice,
                        "packing": packing,
                        "fill": fill,
                        "frame_check": frame,
                        "eshelby_check": check,
                        "peak": peak,
                        "rows": rows,
                        "voxels": voxel_rows(ka, scale) if medium == "standard" else {},
                    },
                    indent=1,
                )
            )
    voxels = voxel_rows(ka, scale) if medium == "standard" else {}
    print("\nvoxels on the same body (stored): degree | cells across: unknowns, error")
    for p, vrows in voxels.items():
        print(f"   p = {p} | " + "; ".join(f"{r['n']}: {r['unknowns']}, {r['error']:.2e}" for r in vrows))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
