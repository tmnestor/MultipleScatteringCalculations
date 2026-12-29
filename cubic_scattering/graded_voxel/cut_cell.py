"""The medium held by a constant cell that a sharp surface cuts.

A cell of the body's medium (stiffness C1, volume fraction f) and the background (C0, fraction 1 - f) can
hold one constant stiffness only.  Four rules for it, all with the volume-weighted mean of the density:

``arithmetic``   C* = f C1 + (1 - f) C0, the projection of the medium onto constants: what
                 ``site.cell_contrast_coefficients`` gives.
``laminate``     the exact stiffness of a stack of thin layers of the two media with normal n (Backus, 1962;
                 Schoenberg and Muir, 1989):

                     C* = <C> - f (1 - f) dC : G(n) : dC,     dC = C1 - C0,

                 G(n)_ijkl = the part of n_i (A^-1)_jk n_l symmetric in ij and in kl, with A_jk = n_i B_ijkl n_l
                 the acoustic tensor of the mixture with the fractions exchanged, B = (1 - f) C1 + f C0.
``directional``  the same with G(n) replaced by its mean over all directions n.  A surface oblique to the
                 grid leaves in the cells a residue of the medium whose Fourier components point in many
                 directions and not along the normal only; this is the correction for a residue with no
                 preferred direction.

``oblique``      the same with G(n) replaced by the mean of G over the directions that a plane of normal n
                 excites in the cubic grid, with the weights that make the scheme's second-order term exact
                 at leading order in the cell size (below).

The weights of ``oblique``.  Let chi be the indicator of the body and P chi its cell means.  For smooth incident
and test waves, constant cells and Galerkin testing, the scheme's term of second order in the contrast is
<P chi, Gam P chi> where the exact one is <chi, Gam chi>; Gam is the static operator, a function G(K/|K|) of the
direction of the wave vector only.  For a plane of normal n, averaged over its position in the cell, chi has
components at K = q n alone, of power 1/q^2, and P chi at K = q n + 2 pi m / d for every integer vector m, of power
S(q n)^2 S(K)^2 / q^2, where S(k) = prod_i sin(k_i d/2) / (k_i d/2) is the transform of a cell.  The difference,

    int dq / q^2 { G(n) - sum_m S(q n)^2 S(q n + 2 pi m / d)^2 G(K_m / |K_m|) },

over its total weight int dq / q^2 (1 - S(q n)^2), which is the plane's sum of f (1 - f) (sum_m S(K_m)^2 = 1), takes
the place of G(n).  For a plane parallel to cell faces every K_m lies along n and the rule is the laminate.  Beyond
second order the fractions are exchanged as in the laminate, which is exact for such a plane and an assumption for
the others.

To first order in the contrast the four are the same, so the scheme's first-order error is untouched.

The same residue when a cell holds chi's projection on the polynomials of degree one (``degree=1`` of
``oblique_operator``): the amplitude S(q n) S(K) becomes sum_c t_c(q n)* t_c(K) over the cell's four orthonormal
functions, t_c their transforms, and S(q n)^2 becomes sum_c |t_c(q n)|^2, the share of the wave the cell can hold.

Conventions.  Axes (0, 1, 2) = (z, x, y); Voigt pairs (0,0), (1,1), (2,2), (1,2), (0,2), (0,1).  The package's
contrast operator maps (u, engineering strain) to (force, stress) with the shear rows of the stress doubled
(``voigt_tmatrix.effective_stiffness_voigt`` has 2 mu there), so a stiffness matrix C in the usual Voigt form
enters as diag(1, 1, 1, 2, 2, 2) C.
"""

import json
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.interpolate import RectBivariateSpline

from ..effective_contrasts import MaterialContrast, ReferenceMedium
from ..special import spherical_jn

RULES = ("arithmetic", "laminate", "directional", "oblique")
VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_ROW_WEIGHTS = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
#: the rule of degree one on normals along (a, b, 1), made by ``scripts/tabulate_oblique_rule.py``
TABLE = Path(__file__).with_name("oblique_rule_degree1.json")
TABLE_NODES = np.linspace(0.0, 1.0, 17)
TABLE_COMPONENTS: list[tuple[int, ...]] = [
    *combinations_with_replacement(range(3), 2),
    *combinations_with_replacement(range(3), 4),
]


def isotropic_stiffness(lam: float, mu: float) -> NDArray:
    """The stiffness tensor c_ijkl of an isotropic medium, shape (3, 3, 3, 3)."""
    d = np.eye(3)
    return (
        lam * np.einsum("ij,kl->ijkl", d, d)
        + mu * np.einsum("ik,jl->ijkl", d, d)
        + mu * np.einsum("il,jk->ijkl", d, d)
    )


def to_voigt(c: NDArray) -> NDArray:
    """The usual 6 x 6 Voigt matrix of a stiffness tensor (stress from engineering strain)."""
    rows = np.array(VOIGT_PAIRS)
    return c[rows[:, None, 0], rows[:, None, 1], rows[None, :, 0], rows[None, :, 1]]


def interface_operator(mixture: NDArray, normals: NDArray) -> NDArray:
    """G(n) of the module docstring for each normal, shape (M, 3, 3, 3, 3)."""
    normals = np.atleast_2d(normals)
    acoustic = np.einsum("mi,ijkl,ml->mjk", normals, mixture, normals)
    g = np.einsum("mi,mjk,ml->mijkl", normals, np.linalg.inv(acoustic), normals)
    g = 0.5 * (g + g.transpose(0, 2, 1, 3, 4))
    return 0.5 * (g + g.transpose(0, 1, 2, 4, 3))


@cache
def _sphere_rule(n_polar: int = 8) -> tuple[NDArray, NDArray]:
    """Directions and weights (sum one) of a product rule on the unit sphere, exact to degree 2 n_polar - 1."""
    x, w = leggauss(n_polar)
    phi = 2.0 * np.pi * np.arange(2 * n_polar) / (2 * n_polar)
    s = np.sqrt(1.0 - x**2)
    dirs = np.stack(
        [np.repeat(x, len(phi)), np.outer(s, np.cos(phi)).ravel(), np.outer(s, np.sin(phi)).ravel()],
        axis=-1,
    )
    return dirs, np.repeat(w, len(phi)) / (2.0 * len(phi))


@cache
def _oblique_rule(
    normal: tuple[float, float, float], m_max: int = 6, u_max: float = 40.0, degree: int = 0
) -> tuple:
    """The second and fourth moments <K_i K_l>, <K_i K_j K_k K_l> of the unit directions K that a plane of this
    normal excites in the grid, with the weights of the module docstring (they sum to one).

    In u = q d / 2, a Gauss rule to ``u_max``.  Beyond it the share held is of order 1 / u^2 and only the first term's
    1 / u^2 counts, added in closed form.  The grid vectors are summed to ``m_max`` on each axis; what is left of
    each axis's sum of sinc^2 lies at large m_i, along that axis, and is put there.
    """
    n = np.array(normal)
    x, w = leggauss(12)
    edges = np.linspace(0.0, u_max, 41)
    half = 0.5 * np.diff(edges)[:, None]
    u = (edges[:-1, None] + half * (1.0 + x)).ravel()
    wu = (half * w).ravel() / u**2
    m = np.arange(-m_max, m_max + 1)
    k = u[:, None, None] * n[None, :, None] + np.pi * m  # K d / 2: (U, axis, m)
    # transforms of each axis's orthonormal functions 1 and sqrt(3) xi (the common factor i of the second drops out)
    f = [spherical_jn(0, k)] + ([np.sqrt(3.0) * spherical_jn(1, k)] if degree == 1 else [])
    functions = [(0, 0, 0)] + ([(1, 0, 0), (0, 1, 0), (0, 0, 1)] if degree == 1 else [])
    at_q = np.array([np.prod([f[c[a]][:, a, m_max] for a in range(3)], axis=0) for c in functions])
    own = (at_q**2).sum(axis=0)  # the share of the wave q n that the cells hold
    amplitude = np.zeros((len(u), len(m), len(m), len(m)))
    for held, c in zip(at_q, functions, strict=True):
        amplitude += np.einsum("u,ua,ub,uc->uabc", held, *(f[c[a]][:, a] for a in range(3)))
    cell = amplitude**2  # its sum over all grid vectors is ``own``
    # what the sum to m_max leaves along each axis, the other two axes' sums being complete
    left = (own[:, None] - (at_q[1:] ** 2).sum(axis=0)[:, None]) * (1.0 - (f[0] ** 2).sum(axis=2))
    if degree == 1:
        for a in range(3):
            left[:, a] += (at_q[1:] ** 2).sum(axis=0) * (1.0 - (f[0][:, a] ** 2).sum(axis=1))
            left[:, a] += at_q[1 + a] ** 2 * ((f[0][:, a] ** 2).sum(axis=1) - (f[1][:, a] ** 2).sum(axis=1))
            left[:, a] -= 2.0 * at_q[0] * at_q[1 + a] * (f[0][:, a] * f[1][:, a]).sum(axis=1)
    kk = np.stack(
        [
            np.broadcast_to(k[:, 0, :, None, None], cell.shape),
            np.broadcast_to(k[:, 1, None, :, None], cell.shape),
            np.broadcast_to(k[:, 2, None, None, :], cell.shape),
        ],
        axis=-1,
    )
    kk = kk / np.linalg.norm(kk, axis=-1, keepdims=True)
    pairs = np.einsum("...i,...j->...ij", kk, kk).reshape(-1, 9)
    weight = (cell * wu[:, None, None, None]).ravel()
    second = (weight @ pairs).reshape(3, 3)
    fourth = (pairs.T @ (weight[:, None] * pairs)).reshape(3, 3, 3, 3)
    # the tails: the exact total along the grid vectors less what was summed, shared as the axes' own tails
    missing = wu @ (own - cell.sum(axis=(1, 2, 3)))
    share = wu @ left
    share = share * (missing / share.sum()) if share.sum() > 0.0 else share
    for i in range(3):
        second[i, i] += share[i]
        fourth[i, i, i, i] += share[i]
    total = float(wu @ (1.0 - own)) + 1.0 / u_max
    along = (
        float(wu @ (1.0 - own)) + 1.0 / u_max + float(wu @ own)
    )  # the weight of G(n): int dq / q^2, cut alike
    nn = np.outer(n, n)
    return (
        (along * nn - second) / total,
        (along * np.einsum("ij,kl->ijkl", nn, nn) - fourth) / total,
    )


def oblique_operator(mixture: NDArray, normal: NDArray, degree: int = 0) -> NDArray:
    """The mean of G over the directions of ``_oblique_rule``, for an isotropic ``mixture``, (3, 3, 3, 3).

    For an isotropic medium G(K)_ijkl = [K_i K_l d_jk / mu - (1 / mu - 1 / (lam + 2 mu)) K_i K_j K_k K_l], made
    symmetric in ij and in kl.  The rule has the symmetry of the cube, so it is computed for the normal with
    sorted positive components and carried to the others.  ``degree`` is that of the polynomials a cell holds chi by.
    """
    lam, mu = mixture[0, 0, 1, 1], mixture[0, 1, 0, 1]
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    order = np.argsort(np.abs(normal), kind="stable")
    second, fourth = _oblique_rule(tuple(np.round(np.abs(normal)[order], 12)), degree=degree)
    q = np.zeros((3, 3))  # takes the sorted frame to the given one
    q[order, np.arange(3)] = np.where(normal[order] < 0.0, -1.0, 1.0)
    second = q @ second @ q.T
    fourth = np.einsum("ia,jb,kc,ld,abcd->ijkl", q, q, q, q, fourth)
    return operator_from_moments(second, fourth, lam, mu)


@cache
def _oblique_table() -> tuple:
    """A cubic spline over (a, b) for each of TABLE_COMPONENTS, the normal being along (a, b, 1)."""
    if not TABLE.exists():
        raise FileNotFoundError(
            f"oblique_moments: the table {TABLE} is missing. It should hold a JSON list of rows of "
            f"{len(TABLE_COMPONENTS)} numbers. Fix: run  PYTHONPATH=. python scripts/tabulate_oblique_rule.py"
        )
    size = len(TABLE_NODES)
    values = np.empty((size, size, len(TABLE_COMPONENTS)))
    swap = [
        TABLE_COMPONENTS.index(tuple(sorted((1, 0, 2)[i] for i in component)))
        for component in TABLE_COMPONENTS
    ]
    pairs = [(i, j) for i in range(size) for j in range(size) if i <= j]
    for (i, j), row in zip(pairs, json.loads(TABLE.read_text()), strict=True):
        values[i, j] = row
        values[j, i] = np.array(row)[swap]
    return tuple(
        RectBivariateSpline(TABLE_NODES, TABLE_NODES, values[..., k]) for k in range(len(TABLE_COMPONENTS))
    )


def oblique_moments(normals: NDArray) -> tuple[NDArray, NDArray]:
    """<K_i K_l> (P, 3, 3) and <K_i K_j K_k K_l> (P, 3, 3, 3, 3) of the rule of degree one at many normals, (P, 3).

    Interpolated in the table of ``scripts/tabulate_oblique_rule.py``, to about 6e-5.
    """
    normals = np.asarray(normals, dtype=float)
    order = np.argsort(np.abs(normals), axis=1, kind="stable")
    size = np.take_along_axis(np.abs(normals), order, axis=1)
    a, b = size[:, 0] / size[:, 2], size[:, 1] / size[:, 2]
    values = np.stack([spline.ev(a, b) for spline in _oblique_table()], axis=1)
    rank = np.argsort(order, axis=1)  # where each axis stands among the sorted ones
    sign = np.where(normals < 0.0, -1.0, 1.0)
    out = []
    for power in (2, 4):
        where = np.zeros((3,) * power, dtype=int)
        for index in np.ndindex(where.shape):
            where[index] = TABLE_COMPONENTS.index(tuple(sorted(index)))
        at = np.array(list(np.ndindex(where.shape)))  # (3^power, power)
        columns = where[tuple(rank[:, at[:, i]] for i in range(power))]
        signs = np.prod([sign[:, at[:, i]] for i in range(power)], axis=0)
        out.append((np.take_along_axis(values, columns, axis=1) * signs).reshape(-1, *where.shape))
    return out[0], out[1]


def operator_from_moments(second: NDArray, fourth: NDArray, lam: float, mu: float) -> NDArray:
    """The mean of G for an isotropic medium from <K_i K_l> and <K_i K_j K_k K_l>; linear in the two."""
    g = np.einsum("...il,jk->...ijkl", second, np.eye(3)) / mu
    g = 0.5 * (g + np.swapaxes(g, -4, -3))
    g = 0.5 * (g + np.swapaxes(g, -2, -1))
    return g - (1.0 / mu - 1.0 / (lam + 2.0 * mu)) * fourth


def cut_cell_stiffness(c1: NDArray, c0: NDArray, fraction: float, rule: str, normal: NDArray) -> NDArray:
    """C* of a cell holding the fraction ``fraction`` of ``c1`` in ``c0``; ``normal`` is the surface's unit
    normal in the cell (its sign does not matter, and only ``laminate`` and ``oblique`` read it).

    Raises:
        ValueError: when the rule is not one of RULES or the fraction is outside [0, 1].
    """
    if rule not in RULES:
        raise ValueError(f"cut_cell_stiffness: rule must be one of {RULES}, got {rule!r}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"cut_cell_stiffness: the fraction must lie in [0, 1], got {fraction}")
    mean = fraction * c1 + (1.0 - fraction) * c0
    if rule == "arithmetic" or fraction in (0.0, 1.0):
        return mean
    exchanged = (1.0 - fraction) * c1 + fraction * c0
    if rule == "laminate":
        g = interface_operator(exchanged, np.asarray(normal, dtype=float) / np.linalg.norm(normal))[0]
    elif rule == "oblique":
        g = oblique_operator(exchanged, normal)
    else:
        dirs, w = _sphere_rule()
        g = np.einsum("m,mijkl->ijkl", w, interface_operator(exchanged, dirs))
    dc = c1 - c0
    return mean - fraction * (1.0 - fraction) * np.einsum("ijmn,mnpq,pqkl->ijkl", dc, g, dc)


def cut_cell_contrasts(
    fractions: NDArray,
    normals: NDArray,
    contrast: MaterialContrast,
    ref: ReferenceMedium,
    omega: float,
    rule: str,
) -> NDArray:
    """The contrast coefficients of constant cells (N, 4, 9, 9), the form ``site.cell_contrast_coefficients_all``
    returns at degree 0, for cells with the given fractions of the body and surface normals.

    Args:
        fractions: Fraction of each cell's volume inside the body, shape (N,).
        normals: The surface's normal in each cell, shape (N, 3); read only in cut cells.
        contrast: The body's contrast.
        ref: Background medium.
        omega: Angular frequency (rad/s).
        rule: One of RULES.
    """
    c0 = isotropic_stiffness(ref.lam, ref.mu)
    c1 = isotropic_stiffness(ref.lam + contrast.Dlambda, ref.mu + contrast.Dmu)
    out = np.zeros((len(fractions), 4, 9, 9), dtype=complex)
    for cell, (f, n) in enumerate(zip(fractions, normals, strict=True)):
        if f == 0.0:
            continue
        out[cell, 0, :3, :3] = omega**2 * f * contrast.Drho * np.eye(3)
        out[cell, 0, 3:, 3:] = _ROW_WEIGHTS[:, None] * to_voigt(
            cut_cell_stiffness(c1, c0, float(f), rule, n) - c0
        )
    return out
