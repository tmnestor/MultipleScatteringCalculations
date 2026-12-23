"""A finite cluster of elastic spheres (``sphere_cluster``): the gates before it is compared with anything.

  * one sphere, at the origin and away from it, is the Mie field (an independent evaluation);
  * the far-field amplitudes are the field at a great distance;
  * at weak contrast the coupling's share of the far field falls as the square of the contrast, and
    without coupling the cluster is the phased sum of single spheres;
  * a pair of unlike spheres is reciprocal: P to P, P to S and S to S;
  * energy: the power taken from the incident wave, read from the forward amplitude, is the power
    scattered, for one sphere and for a strongly coupled pair. Reciprocity cannot see a coupling of the
    wrong size; this can;
  * the coupling of a pair is that of ``layer_kkr.vector_coupling`` in the setting where one translation
    is checked against the direct field (``test_layer_kkr_coupling``, a slow test: run it too).

Run:  conda run -n seismic pytest cubic_scattering/tests/test_sphere_cluster.py -v
"""

import numpy as np
import pytest
from numpy.typing import ArrayLike

from cubic_scattering import layer_kkr as lk
from cubic_scattering import sphere_cluster as sc
from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium
from cubic_scattering.sphere_scattering import compute_elastic_mie, mie_scattered_displacement

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
WEAK = MaterialContrast(Dlambda=2.0e9, Dmu=1.0e9, Drho=100.0)
STRONG = MaterialContrast(Dlambda=3.0e10, Dmu=1.5e10, Drho=1500.0)  # 171%, 67% and 60% of the background
OMEGA = 3000.0  # k_S = 1 / m, k_P = 0.6 / m
K_P, K_S = OMEGA / REF.alpha, OMEGA / REF.beta
Z = np.array([0.0, 0.0, 1.0])

#: the unlike pair of the reciprocity and energy tests: radii 1.0 and 0.7 m, a gap of 0.3 m between them
PAIR_CENTRES = np.array([[0.0, 0.0, 0.0], [1.2, -0.9, 1.3]])
PAIR_NMAX = 2
_PAIR_CACHE: dict = {}


def _pair_blocks() -> np.ndarray:
    return np.array(
        [
            sc.tmatrix_block(OMEGA, 1.0, REF, STRONG, PAIR_NMAX),
            sc.tmatrix_block(OMEGA, 0.7, REF, WEAK, PAIR_NMAX),
        ]
    )


def _solve_pair(mode: str, khat: np.ndarray, pol: np.ndarray | None = None) -> sc.ClusterSolution:
    return sc.solve_cluster(
        PAIR_CENTRES, _pair_blocks(), K_P, K_S, PAIR_NMAX, mode, khat, pol, pair_cache=_PAIR_CACHE
    )


def _unit(v: ArrayLike) -> np.ndarray:
    a = np.array(v, dtype=float)
    return a / np.linalg.norm(a)


def _mie_field(radius: float, contrast: MaterialContrast, nmax: int, pts: np.ndarray) -> np.ndarray:
    """The Mie scattered field for a P wave along z, in this module's (x, y, z).

    ``mie_scattered_displacement`` orders its coordinates (z, x, y), with the wave along its first."""
    mie = compute_elastic_mie(OMEGA, radius, REF, contrast, n_max=nmax)
    return mie_scattered_displacement(mie, pts[:, [2, 0, 1]])[:, [1, 2, 0]]


@pytest.mark.parametrize("contrast", [WEAK, STRONG])
@pytest.mark.parametrize("centre", [(0.0, 0.0, 0.0), (3.0, -2.0, 1.5)])
def test_one_sphere_is_the_mie_field(contrast: MaterialContrast, centre: tuple) -> None:
    nmax, radius = 6, 1.0
    x0 = np.array(centre)
    block = sc.tmatrix_block(OMEGA, radius, REF, contrast, nmax)
    sol = sc.solve_cluster(x0[None, :], block[None], K_P, K_S, nmax, "P", Z)
    rel = np.random.default_rng(3).normal(size=(12, 3))
    rel *= (1.5 + 3.0 * np.random.default_rng(4).random(12))[:, None] / np.linalg.norm(rel, axis=1)[:, None]
    got = sc.scattered_field(sol, x0 + rel)
    want = np.exp(1j * K_P * x0[2]) * _mie_field(radius, contrast, nmax, rel)
    assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max()


def test_the_far_field_is_the_field_at_a_great_distance() -> None:
    sol = _solve_pair("P", _unit((0.3, -0.5, 0.8)))
    d = np.array([_unit((0.2, 0.7, -0.4)), _unit((-0.6, 0.1, 0.5)), _unit((0.5, 0.5, 0.1))])
    a_p, a_s = sc.far_field(sol, d)
    r = 1.0e7
    u = sc.scattered_field(sol, r * d)
    radial = np.sum(u * d, -1)
    want_p = radial * r * np.exp(-1j * K_P * r)
    want_s = (u - radial[:, None] * d) * r * np.exp(-1j * K_S * r)
    assert np.abs(np.sum(a_p * d, -1) - want_p).max() <= 1e-5 * np.abs(want_p).max()
    assert np.abs(a_s - want_s).max() <= 1e-5 * np.abs(want_s).max()
    assert np.abs(np.sum(a_s * d, -1)).max() <= 1e-12 * np.abs(a_s).max()  # A_S is transverse


def test_at_weak_contrast_the_coupling_falls_as_the_square() -> None:
    centres = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.3], [0.4, 2.5, -0.6]])
    khat = _unit((0.3, -0.5, 0.8))
    d = np.array([_unit((0.2, 0.7, -0.4)), _unit((-0.6, 0.1, 0.5))])
    cache: dict = {}
    share, single_sum = [], []
    for eps in (0.02, 0.01):
        con = MaterialContrast(eps * WEAK.Dlambda, eps * WEAK.Dmu, eps * WEAK.Drho)
        blocks = np.array([sc.tmatrix_block(OMEGA, 1.0, REF, con, 1)] * 3)
        on = sc.solve_cluster(centres, blocks, K_P, K_S, 1, "P", khat, pair_cache=cache)
        off = sc.solve_cluster(centres, blocks, K_P, K_S, 1, "P", khat, coupled=False)
        p_on, s_on = sc.far_field(on, d)
        p_off, s_off = sc.far_field(off, d)
        share.append(np.abs(p_on - p_off).max() + np.abs(s_on - s_off).max())
        # without coupling: one sphere at the origin, phased by (k_in - k_out) . x_i for each sphere
        one = sc.solve_cluster(centres[:1], blocks[:1], K_P, K_S, 1, "P", khat)
        p_one, s_one = sc.far_field(one, d)
        phase_p = np.exp(1j * (K_P * (centres @ khat))[None, :] - 1j * K_P * (d @ centres.T)).sum(1)
        phase_s = np.exp(1j * (K_P * (centres @ khat))[None, :] - 1j * K_S * (d @ centres.T)).sum(1)
        single_sum.append(
            max(
                np.abs(p_off - phase_p[:, None] * p_one).max() / np.abs(p_off).max(),
                np.abs(s_off - phase_s[:, None] * s_one).max() / np.abs(s_off).max(),
            )
        )
    assert max(single_sum) <= 1e-12
    assert share[0] / share[1] == pytest.approx(4.0, rel=0.03)


@pytest.mark.parametrize("out", ["P", "S"])
@pytest.mark.parametrize("inc", ["P", "S"])
def test_an_unlike_pair_is_reciprocal(inc: str, out: str) -> None:
    """c_out^2 e_out . A_out(d | wave a) = +-c_in^2 e_in . A_in(-k_a | wave of type out along -d).

    The amplitude of a type is the source the body presents, tested with a plane wave of that type, over
    4 pi rho c^2; exchanging the two waves exchanges the roles. The sign is minus when the observed wave
    is P, because a P wave sent back along -d has polarisation -d where the test wave has +d."""
    speed = {"P": REF.alpha, "S": REF.beta}
    k_a, d = _unit((0.3, -0.5, 0.8)), _unit((-0.6, 0.2, 0.5))
    e_a = k_a if inc == "P" else _unit(np.cross(k_a, (0.0, 0.0, 1.0)))
    e_b = d if out == "P" else _unit(np.cross(d, (1.0, 0.0, 0.0)))
    first = sc.far_field(_solve_pair(inc, k_a, None if inc == "P" else e_a), d[None, :])
    q1 = speed[out] ** 2 * (e_b @ first[0 if out == "P" else 1][0])
    second = sc.far_field(_solve_pair(out, -d, None if out == "P" else e_b), -k_a[None, :])
    q2 = speed[inc] ** 2 * (e_a @ second[0 if inc == "P" else 1][0])
    sign = -1.0 if out == "P" else 1.0
    assert abs(q1 - sign * q2) <= 1e-7 * abs(q1)


@pytest.mark.parametrize("mode", ["P", "S"])
def test_one_sphere_conserves_energy(mode: str) -> None:
    khat = _unit((0.3, -0.5, 0.8))
    pol = None if mode == "P" else _unit(np.cross(khat, (0.0, 0.0, 1.0)))
    block = sc.tmatrix_block(OMEGA, 1.0, REF, STRONG, 4)
    sol = sc.solve_cluster(np.zeros((1, 3)), block[None], K_P, K_S, 4, mode, khat, pol)
    taken = sc.extinguished_power(sol, REF.alpha, REF.beta, mode, khat, pol)
    scattered = sc.scattered_power(sol, REF.alpha, REF.beta)
    assert taken > 0.0
    assert scattered == pytest.approx(taken, rel=1e-9)


@pytest.mark.parametrize("mode", ["P", "S"])
def test_a_coupled_pair_conserves_energy(mode: str) -> None:
    khat = _unit((0.3, -0.5, 0.8))
    pol = None if mode == "P" else _unit(np.cross(khat, (0.0, 0.0, 1.0)))
    sol = _solve_pair(mode, khat, pol)
    alone = sc.solve_cluster(
        PAIR_CENTRES, _pair_blocks(), K_P, K_S, PAIR_NMAX, mode, khat, pol, coupled=False
    )
    taken = sc.extinguished_power(sol, REF.alpha, REF.beta, mode, khat, pol)
    scattered = sc.scattered_power(sol, REF.alpha, REF.beta)
    assert scattered == pytest.approx(taken, rel=1e-6)
    # the coupling matters here: without it the same two spheres do not balance
    taken_alone = sc.extinguished_power(alone, REF.alpha, REF.beta, mode, khat, pol)
    scattered_alone = sc.scattered_power(alone, REF.alpha, REF.beta)
    assert abs(scattered_alone - taken_alone) > 1e-3 * taken_alone


def test_the_coupling_of_a_pair_is_the_validated_translation() -> None:
    """``pair_block`` chooses its own projection radius and number of orders; the result must be that of
    ``layer_kkr.vector_coupling`` with a larger radius and more orders, the setting in which
    ``test_layer_kkr_coupling`` checks one translation against the direct field."""
    offset = PAIR_CENTRES[1] - PAIR_CENTRES[0]
    usual = sc.pair_block(offset, K_P, K_S, PAIR_NMAX)
    extra = 20
    q = 2 * PAIR_NMAX + extra
    g0, _ = lk.vector_coupling(
        lk.single_site_constants(K_P, offset, q),
        lk.single_site_constants(K_S, offset, q),
        K_P,
        K_S,
        PAIR_NMAX,
        rho0=0.8,
        n_eval_extra=extra,
    )
    idx = sc.multipole_index(PAIR_NMAX)
    want = np.array([[g0.get((t, s), 0.0) for s in idx] for t in idx])
    assert np.abs(want).max() > 0.1
    assert np.abs(usual - want).max() <= 1e-7 * np.abs(want).max()


@pytest.mark.parametrize("offset", [(2.0, 0.0, 0.0), (0.0, -2.0, 2.0), (4.0, 2.0, -6.0), (1.2, -0.9, 1.9)])
def test_the_coupler_gives_the_blocks_of_pair_block(offset: tuple) -> None:
    """One projection sphere for every offset, and only the targets kept: the same blocks."""
    coupler = sc.PairCoupler(K_P, K_S, PAIR_NMAX, min_distance=2.0)
    want = sc.pair_block(np.array(offset), K_P, K_S, PAIR_NMAX)
    got = coupler.block(np.array(offset))
    assert np.abs(got - want).max() <= 1e-8 * np.abs(want).max()


def test_a_cluster_solved_through_the_coupler_is_the_same() -> None:
    khat = _unit((0.3, -0.5, 0.8))
    want = _solve_pair("P", khat)
    coupler = sc.PairCoupler(K_P, K_S, PAIR_NMAX, min_distance=float(np.linalg.norm(PAIR_CENTRES[1])))
    got = sc.solve_cluster(PAIR_CENTRES, _pair_blocks(), K_P, K_S, PAIR_NMAX, "P", khat, coupler=coupler)
    assert np.abs(got.scattered - want.scattered).max() <= 1e-8 * np.abs(want.scattered).max()


def test_the_coupler_refuses_an_offset_shorter_than_it_was_built_for() -> None:
    coupler = sc.PairCoupler(K_P, K_S, 1, min_distance=2.0)
    with pytest.raises(ValueError, match="shorter than the least distance") as err:
        coupler.block(np.array([1.0, 0.0, 0.0]))
    assert "min_distance=" in str(err.value)


def test_a_zero_offset_is_refused() -> None:
    with pytest.raises(ValueError, match="offset between the two centres is zero") as err:
        sc.pair_block(np.zeros(3), K_P, K_S, 1)
    assert "nonzero vector in metres" in str(err.value)


def test_mismatched_shapes_are_refused() -> None:
    block = sc.tmatrix_block(OMEGA, 1.0, REF, WEAK, 1)
    with pytest.raises(ValueError, match=r"must be \(N, 3\) and \(N, 10, 10\)") as err:
        sc.solve_cluster(np.zeros((2, 3)), block[None], K_P, K_S, 1, "P", Z)
    assert "tmatrix_block" in str(err.value)


def test_an_observation_on_the_axis_is_refused() -> None:
    block = sc.tmatrix_block(OMEGA, 1.0, REF, WEAK, 1)
    sol = sc.solve_cluster(np.zeros((1, 3)), block[None], K_P, K_S, 1, "P", Z)
    with pytest.raises(ValueError, match="lies on the z axis") as err:
        sc.far_field(sol, Z[None, :])
    assert "sin(theta) > 1e-8" in str(err.value)


def test_an_s_wave_without_polarisation_is_refused() -> None:
    block = sc.tmatrix_block(OMEGA, 1.0, REF, WEAK, 1)
    khat = _unit((0.3, -0.5, 0.8))
    sol = sc.solve_cluster(np.zeros((1, 3)), block[None], K_P, K_S, 1, "P", khat)
    with pytest.raises(ValueError, match="needs its polarisation"):
        sc.extinguished_power(sol, REF.alpha, REF.beta, "S", khat)
