#!/usr/bin/env python3
"""Table cost over a sweep of 256 frequencies: gradient hierarchy (l = 3, linear contrast) against the
first-moment Legendre voxel (p = r = 1), on the graded-sphere grid of Table tab:hiergraded.

A synthetic needs the coupling tables at every frequency of the sweep, so what matters is the cost that is
paid once (whatever depends only on the geometry) and the cost paid again at each frequency. Routes:

  hierarchy, Gauss      ``derivatives.moment_table`` per orbit of the cube group, at each frequency, with
                        the calibrated Gauss order (``gauss_points``); nothing reused.
  hierarchy, k-series   ``derivatives.moment_table_kseries``: the unit-cube coefficients U(t; a, W) once
                        per orbit (independent of the frequency and the cell size), then at each frequency
                        only the sum over t.
  Legendre, quadrature  ``blocks.coupling_block``: the touching blocks by ``near_block`` (Duffy and Gauss,
                        n_q = 12), the rest by the s-form Gauss rule, at each frequency.
  Legendre, series      the touching blocks by ``near_block_series`` (universal moments once, the
                        assembly at each frequency), the rest by ``far_block_series`` (the s-form
                        coefficients of each power of k once per orbit, then only the sum).

Both schemes then form the self table at each frequency (the hierarchy's closed-form distributional
moments; the Legendre self block among the touching ones). The per-frequency cost is timed at four
frequencies of the sweep, k_S a = 0.5 j / 256 for j = 1, 64, 160, 256, and multiplied by 256; the two
hierarchy routes are compared entry by entry at each of them, and so are the two Legendre routes.

The universal moments of the touching blocks are read from their store
(``scripts/data/near_series_moments.npz``), so the one-off cost of the Legendre series is that of one
model, given the store; what the store costs is ``measure_galerkin_near_blocks.py``.

Writes measure_frequency_sweep_cost.json beside this script: every timing, and the totals for 256 and
1024 frequencies. The totals of 1024 use the cost per frequency of the same four samples.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_frequency_sweep_cost.py [n_sub ...]   (default 6 10 14)
"""

import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import measure_ball_gradient_hierarchy as hier  # noqa: E402
import measure_graded_sphere_gradient_hierarchy as gs  # noqa: E402
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.graded_voxel import blocks  # noqa: E402
from cubic_scattering.graded_voxel import derivatives as gd  # noqa: E402

REF, CONTRAST = hier.REF, hier.CONTRAST
N_FREQ = 256
LONG_SWEEP = 1024
KA_MAX = 0.5
SAMPLES = (1, 64, 160, 256)
KSERIES_TOL = 1e-13


def omega_of(j: int) -> float:
    return KA_MAX * j / N_FREQ * REF.beta / gs.RADIUS


def orbits(n_sub: int) -> list[tuple[int, int, int]]:
    """One offset per orbit of the cube group within an n_sub grid, the self cell excluded."""
    n = range(n_sub)
    reps = {gd.canonical_offset((i, j, k)) for i, j, k in itertools.product(n, n, n)}
    reps.discard((0, 0, 0))
    return sorted(reps)


def hierarchy_lists() -> tuple[list, list, gs.Assembler]:
    asm = gs.Assembler(3, 1, omega_of(1), CONTRAST)
    return [gd.as_exponents(d) for d in asm.d_list], [gd.as_exponents(w) for w in asm.w_list], asm


def hierarchy_gauss(reps, side, omega, d_list, w_list) -> dict:
    ks_side = omega / REF.beta * side
    return {
        rep: gd.moment_table(
            side * np.array(rep, float),
            side,
            omega,
            REF,
            d_list,
            w_list,
            gs.gauss_points(max(rep), gs.TABLE_TOL, ks_side),
        )
        for rep in reps
    }


def hierarchy_kseries(reps, side, omega, d_list, w_list) -> dict:
    return {
        rep: gd.moment_table_kseries(rep, side, omega, REF, d_list, w_list, KSERIES_TOL) for rep in reps
    }


def coefficients(reps, d_list, w_list) -> None:
    for r in reps:
        gd.kseries_coefficients(r, tuple(d_list), tuple(w_list))


def legendre(n_sub: int, h: float, omega: float, series: bool) -> dict:
    """The Legendre cell's blocks of one frequency, one offset per orbit, by either route."""
    n = range(n_sub)
    reps = sorted((i, j, k) for i, j, k in itertools.product(n, n, n) if i >= j >= k)
    blocks._NEAR_CACHE.clear()
    out = {}
    for c in reps:
        if series and max(c) <= 1:
            out[c] = blocks.near_block_series(c, h, omega, REF, 10, 4)
        elif series:
            out[c] = blocks.far_block_series(c, h, omega, REF, 10, 4)
        else:
            out[c] = blocks.coupling_block(c, h, omega, REF, 10, 4)
    return out


def worst_difference(a: dict, b: dict) -> float:
    """The largest difference of two sets of blocks, each block relative to its own largest entry."""
    return max(float(np.abs(a[c] - b[c]).max() / np.abs(b[c]).max()) for c in b)


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def route(one_off: float, per_freq: list[float]) -> dict:
    """The cost of one route: the timings, their mean, and the totals of the two sweeps, in seconds."""
    mean = float(np.mean(per_freq))
    return {
        "one_off_s": one_off,
        "per_frequency_s": per_freq,
        "per_frequency_mean_s": mean,
        f"total_{N_FREQ}_s": one_off + N_FREQ * mean,
        f"total_{LONG_SWEEP}_s": one_off + LONG_SWEEP * mean,
    }


def compare(quadrature: dict, series: dict) -> dict:
    """What the series saves over quadrature, and after how many frequencies its one-off cost is back."""
    gain = quadrature["per_frequency_mean_s"] - series["per_frequency_mean_s"]
    return {
        **{
            f"times_cheaper_{n}": quadrature[f"total_{n}_s"] / series[f"total_{n}_s"]
            for n in (N_FREQ, LONG_SWEEP)
        },
        "recovered_after_frequencies": series["one_off_s"] / gain,
    }


def report(name: str, one_off: float, per_freq: list[float]) -> dict:
    cost = route(one_off, per_freq)
    mean, total = cost["per_frequency_mean_s"], cost[f"total_{N_FREQ}_s"]
    print(
        f"  {name:22s} one-off {one_off:8.2f} s   per frequency {mean:8.3f} s "
        f"(range {min(per_freq):.3f}-{max(per_freq):.3f})   {N_FREQ} frequencies {total / 60:7.2f} min",
        flush=True,
    )
    return cost


def main(sizes: list[int]) -> int:
    d_list, w_list, asm = hierarchy_lists()
    machine, grids = machine_record(), []
    for n_sub in sizes:
        side = 2.0 * gs.RADIUS / n_sub
        reps = orbits(n_sub)
        print(
            f"n_sub = {n_sub}: {len(reps)} orbits besides the self cell, cell k_S d up to "
            f"{KA_MAX * 2.0 / n_sub:.3f}",
            flush=True,
        )

        # the self table, common to both hierarchy routes, at each frequency
        t_self = [timed(gs.self_array, side, omega_of(j), asm.d_list, asm.w_list)[1] for j in SAMPLES]

        t_gauss = []
        for j in SAMPLES:
            _, t = timed(hierarchy_gauss, reps, side, omega_of(j), d_list, w_list)
            t_gauss.append(t)

        gd.kseries_coefficients.cache_clear()
        _, t_coef = timed(coefficients, reps, d_list, w_list)
        t_kser, errs = [], []
        for j in SAMPLES:
            ks, t = timed(hierarchy_kseries, reps, side, omega_of(j), d_list, w_list)
            t_kser.append(t)
            ga = hierarchy_gauss(reps, side, omega_of(j), d_list, w_list)
            scale = max(np.abs(ga[r]).max() for r in reps)
            errs.append(max(np.abs(ks[r] - ga[r]).max() for r in reps) / scale)
        print(
            "  k-series against Gauss, max entry / max table, at k_S a = "
            + ", ".join(f"{KA_MAX * j / N_FREQ:.3f}: {e:.1e}" for j, e in zip(SAMPLES, errs, strict=True)),
            flush=True,
        )
        routes = {
            "hierarchy_self": report("hierarchy self", 0.0, t_self),
            "hierarchy_gauss": report("hierarchy Gauss", 0.0, t_gauss),
            "hierarchy_kseries": report("hierarchy k-series", t_coef, t_kser),
        }

        h = gs.RADIUS / n_sub
        by_quad = [timed(legendre, n_sub, h, omega_of(j), False) for j in SAMPLES]
        t_quad = [t for _, t in by_quad]
        # every grid pays its own one-off cost: the store is read again, and contracted again
        for kept in (
            blocks._near_store,
            blocks.universal_moment,
            blocks.near_series_coefficients,
            blocks.far_series_coefficients,
        ):
            kept.cache_clear()
        # the top frequency of the sweep needs the most terms, so this warm-up computes every moment
        _, t_univ = timed(legendre, n_sub, h, omega_of(N_FREQ), True)
        by_ser = [timed(legendre, n_sub, h, omega_of(j), True) for j in SAMPLES]
        t_ser = [t for _, t in by_ser]
        differ = [worst_difference(s, q) for (s, _), (q, _) in zip(by_ser, by_quad, strict=True)]
        routes["legendre_quadrature"] = report("Legendre quadrature", 0.0, t_quad)
        one_off = max(t_univ - float(np.mean(t_ser)), 0.0)
        routes["legendre_series"] = report("Legendre series", one_off, t_ser)
        against = compare(routes["legendre_quadrature"], routes["legendre_series"])
        print(
            f"  Legendre series: {against[f'times_cheaper_{N_FREQ}']:.2f} times cheaper over {N_FREQ} "
            f"frequencies, {against[f'times_cheaper_{LONG_SWEEP}']:.2f} over {LONG_SWEEP}; one-off cost "
            f"recovered after {against['recovered_after_frequencies']:.0f}; worst difference from "
            f"quadrature {max(differ):.1e}",
            flush=True,
        )
        grids.append(
            {
                "n_sub": n_sub,
                "orbits": len(reps),
                "routes": routes,
                "legendre_series_against_quadrature": against,
                "legendre_series_minus_quadrature": differ,
                "hierarchy_kseries_minus_gauss": [float(e) for e in errs],
            }
        )
    path = write_record(
        __file__,
        {
            "machine": machine,
            "sweep": {"frequencies": N_FREQ, "ka_max": KA_MAX, "sampled": list(SAMPLES)},
            "grids": grids,
        },
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main([int(a) for a in sys.argv[1:]] or [6, 10, 14]))
