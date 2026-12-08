"""The graded single site: contrast operators and the 36 x 36 T-matrix T36.

Unknowns psi(x) = sum_b psi_b L_b(xi); the source density Delta(xi) psi(x) = sum_b sum_c E_cb psi_b m_c(xi).
The tested Lippmann-Schwinger equation of one isolated cell is (M - K(0) E) psi = <L, psi0>, with
M = gram_test (x) I_9 and (K E)_ab = sum_c K_ac(0) E_cb.  The source moments are sigma_a = <L_a, Delta psi>
= F psi, F_ab = sum_c <L_a, m_c> E_cb, so

    T36 = F (M - K(0) E)^{-1} M

maps the incident field's Legendre coefficients to the source moments.  Index order: 9 * a + i.
"""

from collections import OrderedDict
from collections.abc import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray

from ..effective_contrasts import MaterialContrast, ReferenceMedium
from ..voigt_tmatrix import effective_stiffness_voigt
from .basis import CONTRAST_NORMS, contrast_values, gram_test, gram_test_source, source_expansion

#: a modulus within this fraction of the background's of zero is zero to round-off
_ZERO_MODULUS = 1e-12


def _check_medium(
    fitted: NDArray,
    centres: NDArray,
    h: float,
    contrast: MaterialContrast,
    ref: ReferenceMedium,
    degree: int,
) -> None:
    """Refuse a fitted contrast that makes a medium no rock can be, somewhere in a cell.

    The medium at a point is the background plus the contrast times the fitted profile there. It must have

    * a positive density;
    * a shear modulus that is not negative (zero is a fluid);
    * a lambda that is not negative. Stability alone would allow lambda down to -2 mu / 3, a Poisson's
      ratio below zero, but the package models waves in rocks, whose Poisson's ratio is not negative
      (V_P / V_S of at least the square root of two), so a negative lambda is an error of the input or
      of the fit and is refused;
    * a positive bulk modulus, lambda + 2 mu / 3 (which the two before it leave open only where both are
      zero).

    There is no upper limit: a cell several times stiffer or denser than the background is a medium. A
    polynomial fit can overshoot the profile it fits, so a profile that is itself admissible can still be
    refused on a coarse grid, most of all in a cell cut by a sharp surface at a strong contrast.

    Args:
        fitted: The fitted profile of each cell at its probe points, shape (N, P).
        centres: The cells' centres (m), shape (N, 3).
        h: Cell half-width (m).
        contrast: The contrast the profile scales.
        ref: Background medium.
        degree: The degree of the fit, for the message.

    Raises:
        ValueError: naming the quantity, its value, the background's and the first cell at fault.
    """
    rho = ref.rho + fitted * contrast.Drho
    mu = ref.mu + fitted * contrast.Dmu
    lam = ref.lam + fitted * contrast.Dlambda
    bulk = lam + 2.0 * mu / 3.0
    bulk_ref = ref.lam + 2.0 * ref.mu / 3.0
    zero = _ZERO_MODULUS * bulk_ref
    for name, unit, value, background, refused, rule in (
        ("density", "kg/m^3", rho, ref.rho, rho.min(axis=1) <= 0.0, "must be positive"),
        ("shear modulus", "Pa", mu, ref.mu, mu.min(axis=1) < -zero, "must not be negative"),
        (
            "lambda",
            "Pa",
            lam,
            ref.lam,
            lam.min(axis=1) < -zero,
            "must not be negative (a rock's Poisson's ratio is not negative)",
        ),
        ("bulk modulus", "Pa", bulk, bulk_ref, bulk.min(axis=1) <= zero, "must be positive"),
    ):
        lowest = value.min(axis=1)
        bad = np.flatnonzero(refused)
        if bad.size:
            n = int(bad[0])
            raise ValueError(
                f"cell_contrast_coefficients: the degree-{degree} fit of the profile makes the {name} "
                f"{lowest[n]:.4g} {unit} at a point of the cell (cell centre {centres[n]} m, half-width "
                f"{h} m), where the background has {background:.4g} {unit}; the {name} {rule}. Fix: "
                "refine the grid (smaller h), so that the fit overshoots the profile less, or pass a "
                "gentler profile or a contrast that keeps the medium admissible."
            )


def contrast_operator(dlam: float, dmu: float, drho: float, omega: float) -> NDArray:
    """Born contrast operator per unit volume, in the package's T_loc convention (9 x 9)."""
    op = np.zeros((9, 9), dtype=complex)
    op[:3, :3] = omega**2 * drho * np.eye(3)
    op[3:, 3:] = effective_stiffness_voigt(dlam, dmu, dmu)
    return op


def cell_contrast_coefficients(
    profile: Callable[[NDArray], float],
    centre: NDArray,
    h: float,
    contrast: MaterialContrast,
    ref: ReferenceMedium,
    omega: float,
    degree: int,
) -> NDArray:
    """L2 projection of profile(x) * contrast onto the cell's contrast basis, as (4 or 10, 9, 9) operators.

    Degrees 0 and 1 return the four coefficients of {1, xi_i}; degree 2 returns the ten of
    basis.CONTRAST_BASIS. The basis is orthogonal, so the first four are the same in both.

    Args:
        profile: Scalar factor multiplying all three contrasts, as a function of position.
        centre: Cell centre (m).
        h: Cell half-width (m).
        contrast: The contrast the profile scales.
        ref: Background medium (for the physical-range check).
        omega: Angular frequency (rad/s).
        degree: 0 keeps the cell mean only; 1 adds the linear moments; 2 the quadratic ones.

    Raises:
        ValueError: when the degree is not 0, 1 or 2, or when the fitted contrast leaves the physical
            range at a corner, edge midpoint, face centre or the centre of the cell.
    """
    coeff = _cell_projection(profile, centre, h, contrast, ref, degree)
    base = contrast_operator(contrast.Dlambda, contrast.Dmu, contrast.Drho, omega)
    return np.array([c * base for c in coeff])


def _cell_projection(
    profile: Callable[[NDArray], float],
    centre: NDArray,
    h: float,
    contrast: MaterialContrast,
    ref: ReferenceMedium,
    degree: int,
) -> NDArray:
    """The frequency-independent part of ``cell_contrast_coefficients``: the profile's L2 projection onto
    the cell's contrast basis (4 or 10 numbers), after the physical-range check."""
    x, w = leggauss(6)
    xi = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    ww = np.einsum("i,j,k->ijk", w, w, w).ravel()
    f = np.array([profile(np.asarray(centre) + h * p) for p in xi])
    if degree not in (0, 1, 2):
        raise ValueError(f"cell_contrast_coefficients: degree must be 0, 1 or 2, got {degree}")
    n_keep = (1, 4, 10)[degree]
    coeff = np.zeros(10 if degree == 2 else 4)
    coeff[:n_keep] = (contrast_values(xi)[:n_keep] * ww) @ f / np.array(CONTRAST_NORMS[:n_keep])
    # a linear fit is extreme at the corners; a quadratic one is sampled on the 27 points {-1, 0, 1}^3
    probes = np.array([[s0, s1, s2] for s0 in (-1, 0, 1) for s1 in (-1, 0, 1) for s2 in (-1, 0, 1)])
    corners = coeff @ contrast_values(probes)[: len(coeff)]
    _check_medium(corners[None, :], np.asarray(centre, dtype=float)[None, :], h, contrast, ref, degree)
    return coeff


class BatchProfile:
    """A contrast profile evaluated at many points in one call: ``batch(points (M, 3)) -> (M,)``.

    ``cell_contrast_coefficients_all`` projects a plain profile point by point, 216 Python calls a cell
    (4.3 million at N = 32, about 15 s); given a ``BatchProfile`` it evaluates every cell's Gauss points in
    one call and projects them in one product. The wrapper still answers a single point, so it can be
    passed wherever a profile of one position is expected.
    """

    def __init__(self, batch: Callable[[NDArray], NDArray]) -> None:
        self.batch = batch

    def __call__(self, x: NDArray) -> float:
        return float(self.batch(np.asarray(x, dtype=float)[None, :])[0])


def _projection_all(
    profile: BatchProfile,
    centres: NDArray,
    h: float,
    contrast: MaterialContrast,
    ref: ReferenceMedium,
    degree: int,
) -> NDArray:
    """``_cell_projection`` for every cell at once, through the profile's batch call: (N, 4 or 10).

    Raises:
        ValueError: as ``_cell_projection``: a degree other than 0, 1 or 2, a batch call that does not
            return one value per point, or a fit that leaves the physical range (naming the first cell).
    """
    if degree not in (0, 1, 2):
        raise ValueError(f"cell_contrast_coefficients: degree must be 0, 1 or 2, got {degree}")
    x, w = leggauss(6)
    xi = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    ww = np.einsum("i,j,k->ijk", w, w, w).ravel()
    pts = (centres[:, None, :] + h * xi[None, :, :]).reshape(-1, 3)
    f = np.asarray(profile.batch(pts), dtype=float)
    if f.shape != (len(pts),):
        raise ValueError(
            f"BatchProfile: the batch call returned shape {f.shape} for {len(pts)} points; it must "
            "return one value per point, shape (M,), for points of shape (M, 3). Fix: make the function "
            "vectorised over the first axis of its argument."
        )
    f = f.reshape(len(centres), len(xi))
    n_keep = (1, 4, 10)[degree]
    coeff = np.zeros((len(centres), 10 if degree == 2 else 4))
    coeff[:, :n_keep] = f @ (contrast_values(xi)[:n_keep] * ww).T / np.array(CONTRAST_NORMS[:n_keep])
    probes = np.array([[s0, s1, s2] for s0 in (-1, 0, 1) for s1 in (-1, 0, 1) for s2 in (-1, 0, 1)])
    corners = coeff @ contrast_values(probes)[: coeff.shape[1]]  # (N, 27)
    _check_medium(corners, centres, h, contrast, ref, degree)
    return coeff


#: frequency-independent projections kept across calls: (key) -> (N, 4 or 10); the last few only
_PROJECTIONS: OrderedDict[tuple, NDArray] = OrderedDict()
_PROJECTIONS_MAX = 4


def cell_contrast_coefficients_all(
    profile: Callable[[NDArray], float],
    centres: NDArray,
    h: float,
    contrast: MaterialContrast,
    ref: ReferenceMedium,
    omega: float,
    degree: int,
) -> NDArray:
    """``cell_contrast_coefficients`` for every cell, shape (N, 4 or 10, 9, 9); the projection once a sweep.

    Only the contrast operator depends on the frequency: the projection of the profile onto each cell's
    basis (216 profile values per cell, 4.3 million Python calls at N = 32, about 23 s) and the
    physical-range check do not. They are computed on the first call and kept, keyed on the profile, the
    cells, the contrast and the medium, so every further frequency of a sweep only multiplies by its
    contrast operator. Equal to the per-cell function exactly (the same products). A ``BatchProfile`` is
    evaluated at every cell's Gauss points in one call and projected in one product, equal to round-off.

    The profile must be a pure function of position: one whose values change between calls with the same
    key would be served its old projection.

    Raises:
        ValueError: as ``cell_contrast_coefficients``.
    """
    centres = np.ascontiguousarray(np.asarray(centres, dtype=float))
    key = (
        profile,
        float(h),
        int(degree),
        centres.shape,
        centres.tobytes(),
        (contrast.Dlambda, contrast.Dmu, contrast.Drho),
        (ref.alpha, ref.beta, ref.rho),
    )
    coeff = _PROJECTIONS.get(key)
    if coeff is None:
        if isinstance(profile, BatchProfile):  # every Gauss point of every cell in one call
            coeff = _projection_all(profile, centres, h, contrast, ref, degree)
        else:
            coeff = np.array([_cell_projection(profile, c, h, contrast, ref, degree) for c in centres])
        _PROJECTIONS[key] = coeff
        while len(_PROJECTIONS) > _PROJECTIONS_MAX:
            _PROJECTIONS.popitem(last=False)
    else:
        _PROJECTIONS.move_to_end(key)
    base = contrast_operator(contrast.Dlambda, contrast.Dmu, contrast.Drho, omega)
    return coeff[:, :, None, None] * base[None, None, :, :]


def single_site_t36(h: float, delta: NDArray, self_block: NDArray) -> NDArray:
    """T36 = F (M - K(0) E)^{-1} M, index 9 * a + i.

    Args:
        h: Cell half-width (m).
        delta: Contrast operator coefficients (4, 9, 9) or (10, 9, 9), see ``basis.source_expansion``.
        self_block: K(0), shape (4, 10, 9, 9) or (4, 20, 9, 9) to match, from
            ``blocks.near_block((0, 0, 0), ...)``.
    """
    e = source_expansion(delta)  # (10 or 20, 4, 9, 9)
    m = np.kron(gram_test(h), np.eye(9))
    ke = np.einsum("acij,cbjk->aibk", self_block[:, : e.shape[0]], e).reshape(36, 36)
    f = np.einsum("ac,cbij->aibj", gram_test_source(h, e.shape[0]), e).reshape(36, 36)
    return f @ np.linalg.solve(m - ke, m)
