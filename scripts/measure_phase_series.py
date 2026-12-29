#!/usr/bin/env python3
"""The series in the wavenumber for distant cells with the phase taken out, on the full elastic blocks.

``blocks.far_block_series`` expands exp(i k r) / r about r = 0, so its terms grow with k_S r and cancel.
``blocks.far_block_phase_series`` takes exp(i k r0) out first, r0 the distance of the cells' centres, once
for each wave speed. This script compares the two, the Gauss rule (``blocks.coupling_block``) and the
choice between the two series (``blocks.distant_block_series``) with the s-form at 32 Gauss points per axis
on each piece, itself checked against 24: relative error in the Frobenius norm.

    accuracy   both degrees of field, offsets from two to 128 cells on and off the axes, k_S h from 1e-4 to 2
    switch     the error of each series against k_S r where both apply, which places PHASE_SERIES_FROM
    cost       the coefficients of one offset (once), and one block at each frequency (warm)

Run:  OMP_NUM_THREADS=8 python -u scripts/measure_phase_series.py
Writes measure_phase_series.json beside this script.
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from timing_record import machine_record, write_record  # noqa: E402

from cubic_scattering.effective_contrasts import ReferenceMedium  # noqa: E402
from cubic_scattering.graded_voxel import blocks  # noqa: E402
from cubic_scattering.graded_voxel.kernel import kernel_9x9  # noqa: E402

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
H = 1.0
FIELDS = {"degree one": (10, 4), "degree two": (35, 10)}
OFFSETS = {
    "degree one": [(2, 0, 0), (2, 1, 1), (4, 3, 2), (8, 0, 0), (11, 7, 5), (16, 0, 0), (32, 0, 0), (64, 0, 0), (75, 74, 73)],
    "degree two": [(2, 0, 0), (2, 1, 1), (4, 3, 2), (16, 0, 0), (75, 74, 73)],
}  # fmt: skip
KS_H = {"degree one": (1e-4, 0.0625, 0.5, 1.0, 2.0), "degree two": (1e-4, 0.5, 2.0)}
ROUTES: dict[str, Callable[..., NDArray]] = {
    "gauss": blocks.coupling_block,
    "plain": blocks.far_block_series,
    "phase": blocks.far_block_phase_series,
    "chosen": blocks.distant_block_series,
}
SWITCH_KSR = (0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 8.0)
SWITCH_OFFSETS = ((2, 0, 0), (4, 3, 2), (16, 0, 0))


def reference(offset: tuple[int, int, int], omega: float, n_q: int, n_source: int, n_test: int) -> NDArray:
    out = blocks._sform(
        offset,
        H,
        (0, 0, 0),
        lambda x: kernel_9x9(x, omega, REF).reshape(len(x), 81),
        n_q,
        n_source,
        n_test,
    )
    return blocks._to_field_rows(out.reshape(n_test, n_source, 9, 9))


def relative(a: NDArray, b: NDArray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def error(route: str, offset: tuple, omega: float, field: str, want: NDArray) -> float | None:
    """The relative error of a route, None where its series is refused."""
    try:
        return relative(ROUTES[route](offset, H, omega, REF, *FIELDS[field]), want)
    except ValueError:
        return None


def reach(offset: tuple) -> float:
    """The largest separation of two points of the cells, in units of h."""
    return 2.0 * float(np.linalg.norm(offset)) + 2.0 * np.sqrt(3.0)


def accuracy(field: str) -> list[dict]:
    rows = []
    for offset in OFFSETS[field]:
        for ks_h in KS_H[field]:
            omega = ks_h * REF.beta / H
            want = reference(offset, omega, 32, *FIELDS[field])
            row = {
                "offset": list(offset),
                "k_S_h": ks_h,
                "k_S_r_max": ks_h * reach(offset),
                "reference_24_against_32": relative(reference(offset, omega, 24, *FIELDS[field]), want),
                "errors": {name: error(name, offset, omega, field, want) for name in ROUTES},
            }
            rows.append(row)
            print(f"  {field} {offset!s:14s} k_S h {ks_h:<7g} k_S r {row['k_S_r_max']:7.2f}  reference "
                  f"{row['reference_24_against_32']:.0e}  "
                  + "  ".join(f"{k} {'refused' if e is None else format(e, '.1e')}" for k, e in row["errors"].items()),
                  flush=True)  # fmt: skip
    return rows


def switch() -> list[dict]:
    rows = []
    for offset in SWITCH_OFFSETS:
        for ks_r in SWITCH_KSR:
            omega = ks_r / reach(offset) * REF.beta / H
            want = reference(offset, omega, 24, *FIELDS["degree one"])
            row = {"offset": list(offset), "k_S_r_max": ks_r}
            row |= {name: error(name, offset, omega, "degree one", want) for name in ("plain", "phase")}
            rows.append(row)
            print(f"  switch {offset!s:12s} k_S r {ks_r:4.1f}: plain {row['plain']:.1e}, phase {row['phase']:.1e}",
                  flush=True)  # fmt: skip
    return rows


def median_time(fn: Callable[[], object], repeats: int = 9) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def cost(field: str) -> list[dict]:
    n_source, n_test = FIELDS[field]
    rows = []
    for offset, ks_h in (((2, 1, 1), 0.5), ((8, 0, 0), 0.5), ((64, 0, 0), 0.0625), ((64, 0, 0), 0.5)):
        omega = ks_h * REF.beta / H
        needed = blocks.phase_series_terms(ks_h)
        row = {
            "offset": list(offset),
            "k_S_h": ks_h,
            "phase_terms": needed,
            "coefficients_plain_s": median_time(
                lambda o=offset: blocks.far_series_coefficients.__wrapped__(o, n_source, n_test), 3
            ),
            "coefficients_phase_s": median_time(
                lambda o=offset, t=needed: blocks.far_phase_coefficients.__wrapped__(
                    o, n_source, n_test, t - 1
                ),
                3,
            ),
        }
        for name in ("gauss", "plain", "phase"):
            row[f"{name}_block_s"] = None
            try:
                ROUTES[name](offset, H, omega, REF, n_source, n_test)
            except ValueError:
                continue
            row[f"{name}_block_s"] = median_time(
                lambda f=ROUTES[name], o=offset, w=omega: f(o, H, w, REF, n_source, n_test)
            )
        rows.append(row)
        print(f"  cost {field}: {row}", flush=True)
    return rows


def main() -> int:
    record = {
        "machine": machine_record(),
        "switch_at": blocks.PHASE_SERIES_FROM,
        "accuracy": {field: accuracy(field) for field in FIELDS},
        "switch": switch(),
        "cost": {field: cost(field) for field in FIELDS},
    }
    write_record(__file__, record)
    for field, rows in record["accuracy"].items():
        print(f"{field}: worst error of the chosen series {max(r['errors']['chosen'] for r in rows):.1e}, of the Gauss "
              f"rule {max(r['errors']['gauss'] for r in rows):.1e}, of the reference "
              f"{max(r['reference_24_against_32'] for r in rows):.1e}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
