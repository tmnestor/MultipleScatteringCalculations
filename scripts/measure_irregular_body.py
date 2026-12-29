#!/usr/bin/env python3
"""An irregular body in three versions of the medium, over a band of frequencies, from one table of moments.

THE BODY has no symmetry: three ellipsoidal lobes of different size, tilt and contrast that overlap. The
contrast of a lobe is its own share of the background's lambda, mu and rho, times 10 x^3 - 15 x^4 + 6 x^5,
x = 1 at its centre and 0 on its surface, so that the medium is continuous with two continuous derivatives, and lambda, mu and rho
vary in different ways through the body. There is no exact solution.

THE VERSIONS, as an inversion or a repeated survey would ask for them:

    first      the body in the background of the papers' sphere;
    changed    one lobe softened (its contrast in lambda, mu and rho replaced), all else the same;
    slower     the first body, with the same relative contrast, in another background (other wave speeds, another
               ratio of them, other density).

Every touching block of every version, frequency, grid and cell size comes from the one stored table of
universal moments (``scripts/data/near_series_moments.npz``); nothing singular is integrated.

WHAT IS MEASURED
    accuracy   the far field at nine directions against a finer model of degree-two cells, for grids of
               degree-one and degree-two cells; and, with the contrast scaled down, against the first-order
               (Born) field of the exact body, whose lobes have a one-dimensional radial integral each: a
               reference that shares nothing with the cells;
    laws       energy: scattered power against the forward amplitude; reciprocity between two directions,
               P to P and P to S;
    cost       the whole time to a section, the solves included, with the touching blocks from the table and
               by quadrature (its static part once, the rest at each frequency). The distant blocks are the
               same in both, by the fastest rule of the package (``coupling_blocks_far_lattice``);
    sections   the scattered displacement at a line of receivers above the body, in time.

Conventions: axis 0 is z, positive down; e^{-i omega t}; a = 100 m bounds the body.

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_irregular_body.py [checks|laws|cost|sections ...]   (default: all)
Writes measure_irregular_body.json (and .npz, the sections) beside this script; a part that is not run keeps
its stored result.
"""

import json
import math
import sys
import time
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from measure_sweep_against_fastest_quadrature import (  # noqa: E402
    TOUCHING,
    touching_dynamic,
    touching_static,
)
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.effective_contrasts import MaterialContrast, ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel import blocks  # noqa: E402
from cubic_scattering.graded_voxel.farfield import (  # noqa: E402
    cell_source_coefficients,
    graded_field,
    source_moments,
)
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft  # noqa: E402
from cubic_scattering.graded_voxel.site import (  # noqa: E402
    BatchProfile,
    cell_contrast_coefficients_all,
)
from cubic_scattering.graded_voxel.solver import GradedVoxelResult  # noqa: E402
from cubic_scattering.sphere_scattering import _voigt_to_tensor  # noqa: E402

A = 100.0  # m: every lobe lies within this radius


class Lobe(NamedTuple):
    """An ellipsoid (centre and semi-axes in units of a, its axes tilted) and its contrast at the centre."""

    centre: tuple[float, float, float]
    semi: tuple[float, float, float]
    tilt: tuple[float, float, float]  # rotations about axes 0, 1, 2 in degrees, applied in that order
    contrast: tuple[float, float, float]  # of lambda, mu and rho, as shares of the background's


def material(lobe: Lobe, ref: ReferenceMedium) -> MaterialContrast:
    lam, mu = ref.rho * (ref.alpha**2 - 2.0 * ref.beta**2), ref.rho * ref.beta**2
    dlam, dmu, drho = lobe.contrast
    return MaterialContrast(dlam * lam, dmu * mu, drho * ref.rho)


def rotation(tilt: tuple[float, float, float]) -> NDArray:
    """The matrix whose columns are the lobe's axes."""
    out = np.eye(3)
    for axis, angle in enumerate(np.radians(tilt)):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        r = np.eye(3)
        r[i, i] = r[j, j] = math.cos(angle)
        r[j, i], r[i, j] = math.sin(angle), -math.sin(angle)
        out = r @ out
    return out


def smooth(x: NDArray) -> NDArray:
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x**2)


def shape(lobe: Lobe, points: NDArray) -> NDArray:
    """The lobe's share of its contrast at points (N, 3) in metres."""
    local = (np.asarray(points) / A - lobe.centre) @ rotation(lobe.tilt) / lobe.semi
    return smooth(1.0 - np.linalg.norm(local, axis=1))


FIRST = (
    Lobe((0.10, -0.25, 0.05), (0.50, 0.68, 0.45), (20.0, -15.0, 25.0), (0.20, 0.20, 0.06)),
    Lobe((-0.20, 0.35, -0.15), (0.40, 0.52, 0.48), (-35.0, 10.0, -30.0), (0.12, 0.16, 0.10)),
    Lobe((0.40, 0.25, 0.25), (0.36, 0.42, 0.40), (0.0, 40.0, 15.0), (-0.16, -0.18, -0.04)),
)  # fmt: skip
CHANGED = (FIRST[0], FIRST[1]._replace(contrast=(-0.06, -0.18, -0.06)), FIRST[2])
PAPER_REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
SLOWER_REF = ReferenceMedium(alpha=4200.0, beta=2300.0, rho=2350.0)
VERSIONS: dict[str, tuple[ReferenceMedium, tuple[Lobe, ...]]] = {
    "first": (PAPER_REF, FIRST),
    "changed": (PAPER_REF, CHANGED),
    "slower": (SLOWER_REF, FIRST),
}

# the incident P wave: 20 degrees from the vertical, going down
INCIDENT = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0)), 0.0])
DIRECTIONS = np.array(
    [
        [math.cos(t), math.sin(t) * math.cos(f), math.sin(t) * math.sin(f)]
        for t, f in zip(np.linspace(0.15, 3.0, 9), np.linspace(0.3, 5.8, 9), strict=True)
    ]
)


@cache
def _batch(geometry: tuple) -> BatchProfile:
    """One profile object for each lobe, so that its projection on the cells is made once a grid."""
    lobe = Lobe(*geometry, (0.0, 0.0, 0.0))
    return BatchProfile(lambda x: shape(lobe, np.asarray(x).reshape(-1, 3)))


def batch(lobe: Lobe) -> BatchProfile:
    return _batch(lobe[:3])


def solve(
    ref: ReferenceMedium,
    lobes: tuple[Lobe, ...],
    omega: float,
    n: int,
    p: int,
    k_hat: NDArray = INCIDENT,
    pol: NDArray | None = None,
    wave: str = "P",
    timings: dict[str, float] | None = None,
) -> GradedVoxelResult:
    """The cell model of n cells across 2a, of degree p in field and contrast."""

    def delta(centres: NDArray, h: float) -> NDArray:
        return np.sum(
            [
                cell_contrast_coefficients_all(
                    batch(lobe), centres, h, material(lobe, ref), ref, omega, degree=p
                )
                for lobe in lobes
            ],
            axis=0,
        )

    # the profile and contrast arguments are not used when cell_delta is given
    return solve_graded_sphere_fft(
        omega, A, ref, material(lobes[0], ref), n, batch(lobes[0]), k_hat, k_hat if pol is None else pol, wave,
        p=p, r=p, gmres_tol=1e-10, cell_delta=delta, timings=timings,
    )  # fmt: skip


def radiated(moment: NDArray, ref: ReferenceMedium, omega: float, r: NDArray, mode: str) -> NDArray:
    """Far-field vector amplitude (e^{ikr}/r removed) in direction r from the sources' moment at k r."""
    speed = ref.alpha if mode == "P" else ref.beta
    k = omega / speed
    q = moment[:3] + 1j * k * (_voigt_to_tensor(moment[3:]) @ r)
    along = (q @ r) * r
    return (along if mode == "P" else q - along) / (4.0 * math.pi * ref.rho * speed**2)


def amplitudes(res: GradedVoxelResult, directions: NDArray) -> NDArray:
    """P and S far-field amplitudes, shape (M, 2, 3)."""
    coef = cell_source_coefficients(res)
    out = []
    for r in directions:
        pair = []
        for mode, speed in (("P", res.ref.alpha), ("S", res.ref.beta)):
            pair.append(
                radiated(source_moments(res, res.omega / speed * r, coef), res.ref, res.omega, r, mode)
            )
        out.append(pair)
    return np.array(out)


def lobe_transform(lobe: Lobe, q: NDArray, n_gauss: int = 60) -> complex:
    """Int shape(x) exp(-i q.x) d^3x of the exact lobe: a stretch and a turn make it a radial integral."""
    x, w = np.polynomial.legendre.leggauss(n_gauss)
    t, w = 0.5 * (x + 1.0), 0.5 * w
    stretched = A * np.array(lobe.semi) * (rotation(lobe.tilt).T @ q)
    radial = (
        4.0
        * math.pi
        * np.sum(w * t**2 * smooth(1.0 - t) * np.sinc(np.linalg.norm(stretched) * t / math.pi))
    )
    return complex(np.prod(lobe.semi) * A**3 * radial * np.exp(-1j * A * (q @ np.array(lobe.centre))))


def born(ref: ReferenceMedium, lobes: tuple[Lobe, ...], omega: float, directions: NDArray) -> NDArray:
    """First-order far-field amplitudes of the exact body for the incident P wave, shape (M, 2, 3)."""
    k_in = omega / ref.alpha * INCIDENT
    strain = 1j * np.outer(k_in, INCIDENT)  # u = d exp(i k d.x): symmetric for a P wave
    out = np.zeros((len(directions), 2, 3), dtype=complex)
    for i, r in enumerate(directions):
        for j, (mode, speed) in enumerate((("P", ref.alpha), ("S", ref.beta))):
            k = omega / speed
            for lobe in lobes:
                c = material(lobe, ref)
                force = omega**2 * c.Drho * INCIDENT
                stress = c.Dlambda * np.trace(strain) * np.eye(3) + 2.0 * c.Dmu * strain
                q = force + 1j * k * stress @ r
                along = (q @ r) * r
                out[i, j] += (
                    (along if mode == "P" else q - along)
                    * lobe_transform(lobe, k * r - k_in)
                    / (4.0 * math.pi * ref.rho * speed**2)
                )
    return out


def weakened(lobes: tuple[Lobe, ...], factor: float) -> tuple[Lobe, ...]:
    return tuple(
        lobe._replace(
            contrast=(factor * lobe.contrast[0], factor * lobe.contrast[1], factor * lobe.contrast[2])
        )
        for lobe in lobes
    )


def relative(a: NDArray, b: NDArray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def energy(res: GradedVoxelResult, n_theta: int = 14) -> float:
    """Scattered power over the power taken from the incident P wave (its forward amplitude), minus one."""
    x, w = np.polynomial.legendre.leggauss(n_theta)
    phi = 2.0 * math.pi * np.arange(2 * n_theta) / (2 * n_theta)
    s = np.sqrt(1.0 - x**2)
    dirs = np.stack(
        [np.repeat(x, 2 * n_theta), np.outer(s, np.cos(phi)).ravel(), np.outer(s, np.sin(phi)).ravel()], 1
    )
    weight = np.repeat(w, 2 * n_theta) * math.pi / n_theta
    size = np.sum(np.abs(amplitudes(res, dirs)) ** 2, axis=2)
    ref = res.ref
    scattered = weight @ (ref.alpha * size[:, 0] + ref.beta * size[:, 1])
    forward = amplitudes(res, INCIDENT[None])[0, 0] @ INCIDENT
    return float(scattered / (ref.alpha * 4.0 * math.pi / (res.omega / ref.alpha) * forward.imag) - 1.0)


def reciprocity(
    ref: ReferenceMedium, lobes: tuple[Lobe, ...], omega: float, n: int, p: int
) -> dict[str, float]:
    """The incident P wave radiating P, and S polarised along e, towards r, against each returned."""
    r = DIRECTIONS[2]
    e = np.cross(r, [0.0, 0.0, 1.0])
    e /= np.linalg.norm(e)
    there = amplitudes(solve(ref, lobes, omega, n, p), r[None])[0]
    back_p = amplitudes(solve(ref, lobes, omega, n, p, -r, -r, "P"), -INCIDENT[None])[0]
    back_s = amplitudes(solve(ref, lobes, omega, n, p, -r, e, "S"), -INCIDENT[None])[0]
    pp, pp_back = there[0] @ r, back_p[0] @ -INCIDENT
    ps, sp = ref.beta**2 * (there[1] @ e), ref.alpha**2 * (back_s[0] @ -INCIDENT)
    return {"P_to_P": float(abs(pp / pp_back - 1.0)), "P_to_S": float(abs(abs(ps / sp) - 1.0))}


CHECK_KA = (1.0, 3.0)
GRIDS = ((1, 6), (1, 8), (1, 12), (1, 16), (2, 6), (2, 8), (2, 10))  # degree, cells across
REFERENCE = (2, 12)
WEAK = 1e-5


def checks() -> dict:
    """The accuracy of each grid."""
    rows = []
    for name, (ref, lobes) in VERSIONS.items():
        for ka in CHECK_KA:
            omega = ka * ref.beta / A
            want = amplitudes(solve(ref, lobes, omega, REFERENCE[1], REFERENCE[0]), DIRECTIONS)
            weak = weakened(lobes, WEAK)
            first_order = born(ref, weak, omega, DIRECTIONS)
            for p, n in GRIDS:
                res = solve(ref, lobes, omega, n, p)
                row = {
                    "version": name, "k_S_a": ka, "degree": p, "across": n,
                    "against_the_finest": relative(amplitudes(res, DIRECTIONS), want),
                    "weak_against_the_exact_first_order": relative(
                        amplitudes(solve(ref, weak, omega, n, p), DIRECTIONS), first_order
                    ),
                }  # fmt: skip
                rows.append(row)
                print(f"  {name:8s} k_S a = {ka}: degree {p}, {n:2d} across: against the finest "
                      f"{row['against_the_finest']:.1e}, weak against the exact first order "
                      f"{row['weak_against_the_exact_first_order']:.1e}", flush=True)  # fmt: skip
    return {
        "reference": {"degree": REFERENCE[0], "across": REFERENCE[1]},
        "weak_factor": WEAK,
        "grids": rows,
    }


LAW_GRIDS = ((1, 8), (1, 16), (2, 8), (2, 12))


def laws() -> list[dict]:
    """Energy and reciprocity on several grids: the scheme does not impose them, so they fall with its error."""
    rows = []
    for name, (ref, lobes) in VERSIONS.items():
        for ka in CHECK_KA:
            omega = ka * ref.beta / A
            for p, n in LAW_GRIDS:
                row = {"version": name, "k_S_a": ka, "degree": p, "across": n}
                row["energy"] = energy(solve(ref, lobes, omega, n, p))
                row |= reciprocity(ref, lobes, omega, n, p)
                rows.append(row)
                print(f"  {name:8s} k_S a = {ka}: degree {p}, {n:2d} across: energy {row['energy']:.1e}, "
                      f"P to P {row['P_to_P']:.1e}, P to S {row['P_to_S']:.1e}", flush=True)  # fmt: skip
    return rows


N_FREQ, KA_MAX, KA_PEAK, DELAY = 48, 3.6, 1.0, 6.3  # the band, the Ricker wavelet's peak, its delay
RECEIVER_Z = -1.5
RECEIVERS = np.linspace(-2.0, 2.0, 41)
SECTION_GRID = (2, 8)
SECTION_CHECK = (1, 12)


def band(ref: ReferenceMedium) -> NDArray:
    """The frequencies of a version: the same k_S a in each."""
    return (np.arange(N_FREQ) + 1) * KA_MAX * ref.beta / A / N_FREQ


def section(name: str, p: int, n: int) -> tuple[NDArray, NDArray]:
    """Time (in a/beta), the scattered displacement (time, receiver, component)."""
    ref, lobes = VERSIONS[name]
    omegas = band(ref)
    points = A * np.stack(
        [np.full(len(RECEIVERS), RECEIVER_Z), RECEIVERS, np.zeros(len(RECEIVERS))], axis=1
    )
    spec = np.zeros((N_FREQ, len(RECEIVERS), 3), dtype=complex)
    for i, omega in enumerate(omegas):
        spec[i] = graded_field(solve(ref, lobes, omega, n, p), points, strain=False)[0]
    w = omegas * A / ref.beta  # in units of beta / a
    wavelet = (w / KA_PEAK) ** 2 * np.exp(-((w / KA_PEAK) ** 2)) * np.exp(1j * w * DELAY / KA_PEAK)
    t = np.linspace(0.0, 2.0 * math.pi / (w[1] - w[0]), 1024, endpoint=False)
    traces = (np.exp(-1j * np.outer(t, w)) @ (wavelet[:, None, None] * spec).reshape(N_FREQ, -1)).real
    traces = traces.reshape(len(t), len(RECEIVERS), 3) * (w[1] - w[0]) / math.pi
    return t, traces


def sections() -> dict:
    """The three sections, each checked against a grid of the other degree."""
    out: dict = {
        "grid": SECTION_GRID,
        "check_grid": SECTION_CHECK,
        "frequencies": N_FREQ,
        "k_S_a_max": KA_MAX,
    }
    arrays: dict[str, NDArray] = {"receivers": RECEIVERS}
    rows = []
    for name in VERSIONS:
        t, u = section(name, *SECTION_GRID)
        _, v = section(name, *SECTION_CHECK)
        peak = float(np.abs(u).max())
        late = float(np.abs(u[t > 0.6 * t[-1]]).max() / peak)
        rows.append({"version": name, "difference_over_peak": float(np.abs(u - v).max() / peak),
                     "late_over_peak": late})  # fmt: skip
        arrays |= {"time": t, name: u.astype(np.float32)}
        print(f"  {name:8s} section: the two grids differ by {rows[-1]['difference_over_peak']:.1e} of the peak; "
              f"last 40% of the record {late:.1e}", flush=True)  # fmt: skip
    peak = float(np.abs(arrays["first"]).max())
    out["changed_minus_first_over_peak"] = float(np.abs(arrays["changed"] - arrays["first"]).max() / peak)
    out["versions"] = rows
    np.savez_compressed(Path(__file__).with_suffix(".npz"), **arrays)
    return out


TIMED = 4  # frequencies sampled across the band


def grid_cost(p: int, n: int) -> dict:
    """Seconds at each sampled frequency for every step to the section, both routes to the touching blocks."""
    n_test, n_source = (4, 10) if p == 1 else (10, 35)
    ref, lobes = VERSIONS["first"]
    h = A / n
    points = A * np.stack(
        [np.full(len(RECEIVERS), RECEIVER_Z), RECEIVERS, np.zeros(len(RECEIVERS))], axis=1
    )
    t0 = time.perf_counter()
    for c in TOUCHING:  # the first use reads the table and contracts it once
        blocks.near_block_series(c, h, KA_MAX * ref.beta / A, ref, n_source, n_test)
    first_use = time.perf_counter() - t0
    t0 = time.perf_counter()
    static = [touching_static(c, h, ref, n_source, n_test) for c in TOUCHING]
    static_once = time.perf_counter() - t0
    # the projection of the medium, the symmetry tables and the quadrature rules, made once and kept
    solve(ref, lobes, band(ref)[0], n, p)
    touching_dynamic(TOUCHING[0], h, band(ref)[0], ref, n_source, n_test)
    steps: dict[str, list[float]] = {
        k: [] for k in ("table", "quadrature", "rest_of_operator", "solve", "receivers")
    }
    differ, cells = [], 0
    for i in np.linspace(0, N_FREQ - 1, TIMED).astype(int):
        omega = float(band(ref)[i])
        t0 = time.perf_counter()
        s = [blocks.near_block_series(c, h, omega, ref, n_source, n_test) for c in TOUCHING]
        t1 = time.perf_counter()
        q = [
            touching_dynamic(c, h, omega, ref, n_source, n_test) + f
            for c, f in zip(TOUCHING, static, strict=True)
        ]
        t2 = time.perf_counter()
        timings: dict[str, float] = {}
        res = solve(ref, lobes, omega, n, p, timings=timings)
        t3 = time.perf_counter()
        graded_field(res, points, strain=False)
        t4 = time.perf_counter()
        steps["table"].append(t1 - t0)
        steps["quadrature"].append(t2 - t1)
        steps["rest_of_operator"].append(timings["kernel_s"] - (t1 - t0))
        steps["solve"].append(timings["solve_s"])
        steps["receivers"].append(t4 - t3)
        differ.append(max(relative(x, y) for x, y in zip(q, s, strict=True)))
        cells = len(res.centres)
    mean = {k: float(np.mean(v)) for k, v in steps.items()}
    shared = mean["rest_of_operator"] + mean["solve"] + mean["receivers"]
    runs = N_FREQ * len(VERSIONS)
    media = len({(r.alpha, r.beta, r.rho) for r, _ in VERSIONS.values()})
    return {
        "degree": p,
        "across": n,
        "cells": cells,
        "unknowns": cells * 9 * n_test,
        "first_use_s": first_use,
        "static_once_s": static_once,
        "per_frequency_s": steps,
        "per_frequency_mean_s": mean,
        "largest_difference_of_the_routes": max(differ),
        "all_versions_table_s": first_use + runs * (shared + mean["table"]),
        "all_versions_quadrature_s": media * static_once + runs * (shared + mean["quadrature"]),
    }


def cost() -> dict:
    """What the three sections cost in all, by either route to the touching blocks."""
    out = {
        "machine": machine_record(),
        "frequencies": N_FREQ,
        "versions": len(VERSIONS),
        "sampled": TIMED,
        "grids": [grid_cost(p, n) for p, n in (SECTION_GRID, SECTION_CHECK)],
    }
    for row in out["grids"]:
        steps = ", ".join(f"{k} {v:.3f}" for k, v in row["per_frequency_mean_s"].items())
        print(f"  degree {row['degree']}, {row['across']} across, {row['unknowns']} unknowns: seconds a frequency: "
              f"{steps}; once: table read {row['first_use_s']:.1f} s, static part {row['static_once_s']:.1f} s; all "
              f"sections {row['all_versions_table_s'] / 60:.2f} min with the table, "
              f"{row['all_versions_quadrature_s'] / 60:.2f} by quadrature; routes differ by "
              f"{row['largest_difference_of_the_routes']:.1e}", flush=True)  # fmt: skip
    return out


PARTS = {"checks": checks, "laws": laws, "cost": cost, "sections": sections}


def main(wanted: list[str]) -> int:
    path = Path(__file__).with_suffix(".json")
    for name in wanted:
        t0 = time.perf_counter()
        print(name, flush=True)
        part = PARTS[name]()
        print(f"  [{time.perf_counter() - t0:.0f} s]", flush=True)
        # read again just before writing: two parts may run side by side
        record = json.loads(path.read_text()) if path.exists() else {}
        record.pop("script", None)
        write_record(__file__, {**record, name: part})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or list(PARTS)))
