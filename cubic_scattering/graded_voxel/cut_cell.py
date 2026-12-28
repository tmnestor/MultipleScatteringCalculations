"""The medium held by a constant cell that a sharp surface cuts.

A cell of the body's medium (stiffness C1, volume fraction f) and the background (C0, fraction 1 - f) can
hold one constant stiffness only.  Three rules for it, all with the volume-weighted mean of the density:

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

To first order in the contrast the three are the same, so the scheme's first-order error is untouched.

Conventions.  Axes (0, 1, 2) = (z, x, y); Voigt pairs (0,0), (1,1), (2,2), (1,2), (0,2), (0,1).  The package's
contrast operator maps (u, engineering strain) to (force, stress) with the shear rows of the stress doubled
(``voigt_tmatrix.effective_stiffness_voigt`` has 2 mu there), so a stiffness matrix C in the usual Voigt form
enters as diag(1, 1, 1, 2, 2, 2) C.
"""

from functools import cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray

from ..effective_contrasts import MaterialContrast, ReferenceMedium

RULES = ("arithmetic", "laminate", "directional")
VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_ROW_WEIGHTS = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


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


def cut_cell_stiffness(c1: NDArray, c0: NDArray, fraction: float, rule: str, normal: NDArray) -> NDArray:
    """C* of a cell holding the fraction ``fraction`` of ``c1`` in ``c0``; ``normal`` is the surface's unit
    normal in the cell (its sign does not matter, and only ``laminate`` reads it).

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
