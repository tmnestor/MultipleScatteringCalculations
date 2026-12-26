#!/usr/bin/env python3
"""The cost of a frequency sweep of the Legendre cell's single-site T-matrix, and the range of the series.

The closed form of ``derive_legendre_cell_dynamic.py`` gives the self block as K = sum_n (k_S h)^n K_n with
coefficients that depend on neither the frequency, the cell size nor the medium. A sweep then costs, per
frequency, a matrix polynomial and the inverse: one 36 x 36 solve, or, on the eight irreducible
representations, the closed-form inverse of each block (the Schur complement on its displacement unknown, the
complement of order at most three inverted by Cramer's rule). Measured here, per frequency, against

  quadrature: ``blocks.near_block`` (Duffy and Gauss rules for the singular static terms, Gauss rules for
              the dynamic remainder), recomputed at each frequency, then ``site.single_site_t36``;
  series:     ``blocks.near_block_series`` (the package's series of universal moments, cached after the first
              frequency), then ``single_site_t36``;

and the accuracy of the closed form truncated at n = N against quadrature over k_S h, which sets the range of
the truncated series (every further power is available in closed form). The one-off cost is measured too:
the exact moments are derived again from nothing, on four processes, and assembled and reduced.

Every sweep is timed three times; the medians are printed and all of them are stored, with the errors, in
measure_legendre_cell_sweep.json beside this script.

Run:  python -u scripts/measure_legendre_cell_sweep.py     (after derive_legendre_cell_dynamic.py)
"""

import pickle
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import derive_legendre_cell_dynamic as derive  # noqa: E402
from derive_legendre_cell_dynamic import (  # noqa: E402
    BASIS,
    OUT,
    REF,
    irrep_t,
    numeric_k,
    reduce_on_irreps,
)
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.graded_voxel import blocks as package_blocks  # noqa: E402
from cubic_scattering.graded_voxel.blocks import (  # noqa: E402
    near_block,
    near_block_series,
)
from cubic_scattering.graded_voxel.site import (  # noqa: E402
    contrast_operator,
    single_site_t36,
)

H = 1.0
DLAM, DMU, DRHO = 2.0e9, 1.0e9, 100.0
REPEATS = 3
WORKERS = 4


def delta_at(omega: float) -> np.ndarray:
    d = np.zeros((4, 9, 9), dtype=complex)
    d[0] = contrast_operator(DLAM, DMU, DRHO, omega)
    return d


def derivation_cost(n_max: int) -> dict:
    """Seconds to derive the exact moments from nothing and to assemble the exact series from them."""
    kept = derive.CACHE
    with tempfile.TemporaryDirectory() as empty:
        derive.CACHE = Path(empty) / "moments.pkl"
        try:
            t0 = time.perf_counter()
            exact = derive.exact_moments(n_max, workers=WORKERS)
            t_moments = time.perf_counter() - t0
        finally:
            derive.CACHE = kept
    t0 = time.perf_counter()
    derive.series_blocks(exact, n_max)
    return {
        "moments": len(exact),
        "processes": WORKERS,
        "moments_s": t_moments,
        "assembly_s": time.perf_counter() - t0,
    }


def cost_per_call(fn: Callable[[float], object], points: np.ndarray) -> list[float]:
    """Seconds per point of a sweep of ``fn`` over ``points``, once for each repeat."""
    out = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for x in points:
            fn(float(x))
        out.append((time.perf_counter() - t0) / len(points))
    return out


def main() -> int:
    machine = machine_record()
    data = pickle.loads((OUT / "series_blocks.pkl").read_bytes())
    blocks, consts, n_max = data["blocks"], data["constants"], data["n_max"]
    values = {c: float(sp.N(c, 40)) for c in consts}
    gamma = REF.beta / REF.alpha

    # one-off: the numerical coefficient matrices K_n (h = 1), and the reduced blocks
    t0 = time.perf_counter()
    k_n = []
    for n in range(n_max + 1):
        # K_n alone: numeric_k at k_S h = 1 on a series holding only the power n
        trunc = [
            (blocks[m][0], blocks[m][1]) if m == n else ([[{}] * 36 for _ in range(36)],) * 2
            for m in range(n + 1)
        ]
        k_n.append(
            numeric_k(trunc, values, 1.0, H, gamma, REF.mu, n)
            .reshape(4, 4, 9, 9)
            .transpose(0, 2, 1, 3)
            .reshape(36, 36)
        )
    t_coeff = time.perf_counter() - t0
    t0 = time.perf_counter()
    reduced = reduce_on_irreps(blocks)
    t_reduce = time.perf_counter() - t0
    print(
        f"one-off: numerical K_0..K_{n_max} {t_coeff:.1f} s; exact reduction on the irreps {t_reduce:.1f} s"
    )
    one_off = derivation_cost(n_max)
    one_off |= {"reduction_s": t_reduce, "numerical_coefficients_s": t_coeff}
    one_off["total_s"] = sum(v for k, v in one_off.items() if k.endswith("_s"))
    print(
        f"one-off: {one_off['moments']} exact moments {one_off['moments_s']:.1f} s on {WORKERS} processes, "
        f"assembly {one_off['assembly_s']:.1f} s; everything {one_off['total_s']:.1f} s"
    )

    gram = np.kron(np.diag([8.0, 8 / 3, 8 / 3, 8 / 3]) * H**3, np.eye(9))

    def t36_closed(kh: float) -> np.ndarray:
        k = sum(kh**n * k_n[n] for n in range(n_max + 1))
        dl = np.kron(np.eye(4), delta_at(kh / H * REF.beta)[0])
        return gram @ dl @ np.linalg.solve(gram - k @ dl, gram)

    # the reduced blocks as numbers, once: N_Gamma = sum_n (k_S h)^n [w_A(n) NA_n + w_B(n) NB_n] / (4 pi mu)
    from derive_legendre_cell_dynamic import lin_value

    def inv_small(s: np.ndarray) -> np.ndarray:
        """Inverse of a 1 x 1, 2 x 2 or 3 x 3 matrix by Cramer's rule (adjugate over determinant)."""
        k = len(s)
        if k == 1:
            return 1.0 / s
        if k == 2:
            return np.array([[s[1, 1], -s[0, 1]], [-s[1, 0], s[0, 0]]]) / (
                s[0, 0] * s[1, 1] - s[0, 1] * s[1, 0]
            )
        adj = np.array(
            [
                [
                    s[(j + 1) % 3, (i + 1) % 3] * s[(j + 2) % 3, (i + 2) % 3]
                    - s[(j + 1) % 3, (i + 2) % 3] * s[(j + 2) % 3, (i + 1) % 3]
                    for j in range(3)
                ]
                for i in range(3)
            ]
        )
        return adj / (s[0] @ adj[:, 0])

    def schur_inverse(x: np.ndarray, o: list[int], has_disp: bool) -> np.ndarray:
        """(I - X)^-1 by the Schur complement on the displacement unknown o[0] (Eq. schurcomplement), the
        complement S inverted by Cramer's rule; with no displacement unknown, Cramer's rule on I - X."""
        k = len(x)
        if not has_disp:
            return inv_small(np.eye(k) - x)
        xo = x[np.ix_(o, o)]
        a, b, c = 1.0 - xo[0, 0], -xo[0, 1:], -xo[1:, 0]
        if k == 1:
            return np.array([[1.0 / a]])
        s_inv = inv_small(np.eye(k - 1) - xo[1:, 1:] - np.outer(c, b) / a)
        sc, bs = s_inv @ c, b @ s_inv
        inv = np.empty((k, k), dtype=complex)
        inv[0, 0] = 1.0 / a + b @ sc / a**2
        inv[0, 1:], inv[1:, 0], inv[1:, 1:] = -bs / a, -sc / a, s_inv
        back = np.empty_like(inv)
        back[np.ix_(o, o)] = inv
        return back

    num = []
    for name, r in reduced.items():
        k = len(r["M"])
        disp = [i for i, vec in enumerate(BASIS[name]) if all(c < 3 for _, c in vec)]
        order = disp + [i for i in range(k) if i not in disp]  # the displacement unknown first, if any
        na = np.array(
            [
                [[lin_value(r["NA"][n][i][j], values) for j in range(k)] for i in range(k)]
                for n in range(n_max + 1)
            ]
        )
        nb = np.array(
            [
                [[lin_value(r["NB"][n][i][j], values) for j in range(k)] for i in range(k)]
                for n in range(n_max + 1)
            ]
        )
        v = r["V"]
        num.append(
            (
                na,
                nb,
                np.diag([float(x) for x in r["M"]]),
                np.linalg.solve(v.T @ v, v.T),
                v,
                order,
                bool(disp),
            )
        )
    pw = np.arange(n_max + 1)
    fact = np.array([float(sp.factorial(n)) for n in pw])
    fact2 = np.array([float(sp.factorial(n + 2)) for n in pw])

    def t_irreps(kh: float) -> list[np.ndarray]:
        d36 = np.kron(np.eye(4), delta_at(kh / H * REF.beta)[0])
        wa = (1j * kh) ** pw / fact
        wb = -((1j * kh) ** pw) * (1.0 - gamma ** (pw + 2)) / fact2
        out = []
        for na, nb, m_g, pinv, v, order, has_disp in num:
            n_g = (np.tensordot(wa, na, 1) + np.tensordot(wb, nb, 1)) / (4.0 * np.pi * REF.mu)
            d_g = pinv @ d36 @ v
            out.append(m_g @ d_g @ schur_inverse(n_g @ d_g, order, has_disp))
        return out

    worst = max(
        np.abs(a - b).max()
        for a, b in zip(
            t_irreps(0.1),
            [
                irrep_t(r, values, 0.1, gamma, REF.mu, delta_at(0.1 * REF.beta)[0], n_max)
                for r in reduced.values()
            ],
            strict=True,
        )
    )
    print(f"numerical irrep blocks reproduce the exact ones to {worst:.1e} (absolute)")

    # the closed form's 36 x 36 against the single_site_t36 convention, once
    kh = 0.1
    t_q = single_site_t36(H, delta_at(kh * REF.beta), near_block((0, 0, 0), H, kh * REF.beta, REF, n_q=14))
    t36_error = float(np.abs(t36_closed(kh) - t_q).max() / np.abs(t_q).max())
    print(f"closed-form T36 against quadrature at k_S h = 0.1: {t36_error:.1e}")

    # cost per frequency over a sweep; near_block keeps its blocks, so they are dropped before each repeat's points
    def by_quadrature(kh: float) -> None:
        package_blocks._NEAR_CACHE.clear()
        near = near_block((0, 0, 0), H, kh * REF.beta, REF, n_q=14)
        single_site_t36(H, delta_at(kh * REF.beta), near)

    def by_series(kh: float) -> None:
        near = near_block_series((0, 0, 0), H, kh * REF.beta, REF, n_source=10, n_test=4)
        single_site_t36(H, delta_at(kh * REF.beta), near)

    sweep, long_sweep = np.linspace(0.01, 0.3, 24), 0.01 + 0.29 * np.arange(2000) / 2000
    by_series(0.5)  # fill the moment cache
    routes = {
        "quadrature": ("quadrature (near_block) + single_site_t36", by_quadrature, sweep),
        "package_series": ("package series (near_block_series) + single_site_t36", by_series, sweep),
        "closed_form_36x36": (f"closed form, 36 x 36 (n <= {n_max})", t36_closed, long_sweep),
        "closed_form_irreps": (
            f"closed form, irreducible blocks, Schur + Cramer (n <= {n_max})",
            t_irreps,
            long_sweep,
        ),
    }
    costs: dict[str, dict] = {}
    print("cost per frequency, the median of the repeats:")
    for key, (name, fn, points) in routes.items():
        runs = cost_per_call(fn, points)
        sec = statistics.median(runs)
        base = costs["quadrature"]["per_frequency_s"] if costs else sec
        costs[key] = {"per_frequency_s": sec, "repeats_s": runs, "times_cheaper": base / sec}
        print(f"   {name:58s} {sec * 1e3:10.3f} ms   ({base / sec:8.0f}x)", flush=True)
    recovered = one_off["total_s"] / (
        costs["quadrature"]["per_frequency_s"] - costs["closed_form_irreps"]["per_frequency_s"]
    )
    print(f"   the one-off cost is recovered after {recovered:.1f} frequencies")

    # range: the truncated closed form against quadrature over k_S h
    print(f"accuracy of the closed form truncated at n = {n_max} (and at n = 4) against quadrature:")
    accuracy = []
    for kh in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        omega = kh * REF.beta
        t_q = single_site_t36(H, delta_at(omega), near_block((0, 0, 0), H, omega, REF, n_q=14))
        t_s = single_site_t36(
            H, delta_at(omega), near_block_series((0, 0, 0), H, omega, REF, n_source=10, n_test=4)
        )
        dl = np.kron(np.eye(4), delta_at(omega)[0])
        errs = []
        for top in (n_max, 4):
            k_top = sum(kh**n * k_n[n] for n in range(top + 1))
            t_c = gram @ dl @ np.linalg.solve(gram - k_top @ dl, gram)
            errs.append(np.abs(t_c - t_q).max() / np.abs(t_q).max())
        package = float(np.abs(t_s - t_q).max() / np.abs(t_q).max())
        print(
            f"   k_S h = {kh:<4}: n <= {n_max} {errs[0]:.1e}   n <= 4 {errs[1]:.1e}   "
            f"(package series against quadrature {package:.1e})",
            flush=True,
        )
        accuracy.append(
            {
                "kh": kh,
                f"error_to_n{n_max}": float(errs[0]),
                "error_to_n4": float(errs[1]),
                "package_series_error": package,
            }
        )
    path = write_record(
        __file__,
        {
            "machine": machine,
            "n_max": n_max,
            "one_off": one_off,
            "cost": costs,
            "one_off_recovered_after_frequencies": recovered,
            "irrep_blocks_error": float(worst),
            "t36_error_at_kh_0.1": t36_error,
            "accuracy_against_quadrature": accuracy,
        },
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
