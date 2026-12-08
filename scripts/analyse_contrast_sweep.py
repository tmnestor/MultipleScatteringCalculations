"""The two-term law against the strength of the contrast: one table from the stored sweep.

The sweep is ``measure_two_term_fft.py`` at k_S a = 2 on the thin-shell sphere (core 0.75 a) and on the
sharp uniform sphere, with the standard contrast multiplied by 1, 2, 4, 8, 16 and 32 (``--scale``), cells
of degree 0, 1 and 2, uniform grids of 8, 16 and 24 cells across. This script reads the files that sweep
stored and gives, for each body, multiple and degree, on the grid of 24 across:

    nu       the nonlinear fraction of the exact response (largest |exact - first-order term| over the
             nine directions, as a fraction of the peak);
    F        the solved error less the first-order error, divided by nu x the relative projection error:
             the factor of the law as the scheme delivers it, 1 where the law's linear form is exact;
    error    the solved error; products  the matrix products of the solve.

Where a file has no grid of 24 across the nearest stored grids are given and named. Where there is no
file, the entry is marked refused if ``measure_cut_cell_overshoot.json`` says that the fit of the medium
at that degree, grid and multiple makes lambda, a modulus or the density negative in some cell.

It also gives what each multiple is as a medium: the contrast of lambda, the shear modulus and the density
as fractions of the background's, and the P and S speeds and the P impedance against the background's.

Run:
    conda run -n seismic python -u scripts/analyse_contrast_sweep.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).with_suffix(".json")
SCALES = (1, 2, 4, 8, 16, 32)
BODIES = {"shell": ("0.75", ""), "sharp": ("1", "_sharp")}
GRID = 24


def medium(scale: float) -> dict[str, float]:
    lam, mu, rho = (
        REF.lam + scale * CONTRAST.Dlambda,
        REF.mu + scale * CONTRAST.Dmu,
        REF.rho + scale * CONTRAST.Drho,
    )
    alpha, beta = float(np.sqrt((lam + 2.0 * mu) / rho)), float(np.sqrt(mu / rho))
    return {
        "dlambda_over_lambda": scale * CONTRAST.Dlambda / REF.lam,
        "dmu_over_mu": scale * CONTRAST.Dmu / REF.mu,
        "drho_over_rho": scale * CONTRAST.Drho / REF.rho,
        "alpha_ratio": alpha / REF.alpha,
        "beta_ratio": beta / REF.beta,
        "p_impedance_ratio": rho * alpha / (REF.rho * REF.alpha),
    }


def first_failure(overshoot: dict, body: str, degree: int, n: int) -> float | None:
    """The lowest multiple at which the fitted medium of this body, degree and grid is refused."""
    if degree == 0:
        return None
    for row in overshoot["rows"]:
        if (row["body"], row["degree"], row["n"]) == (body, degree, n):
            got = [v for v in row["first_multiple_that_fails"].values() if v is not None]
            return min(got) if got else None
    raise SystemExit(f"measure_cut_cell_overshoot.json has no row for {body}, degree {degree}, n = {n}")


def main() -> int:
    overshoot = json.loads((HERE / "measure_cut_cell_overshoot.json").read_text())
    table = []
    for body, (core, shape) in BODIES.items():
        print(f"\n{body}: multiple | nu | F at degree 0, 1, 2 (grid of {GRID} across) | products | error")
        for scale in SCALES:
            suffix = shape + ("" if scale == 1 else f"_scale{scale}")
            entry: dict = {"body": body, "scale": scale, "medium": medium(scale), "degrees": {}}
            cells = []
            for p in (0, 1, 2):
                path = HERE / f"measure_two_term_fft_ka2_core{core}_p{p}{suffix}.json"
                limit = first_failure(overshoot, body, p, GRID)
                if not path.exists():
                    if limit is None or scale < limit:
                        raise SystemExit(f"{path.name} is missing though the medium is admissible: run it")
                    entry["degrees"][p] = {"refused": True, "first_multiple_that_fails": limit}
                    cells.append("refused")
                    continue
                data = json.loads(path.read_text())
                if data["ka_s"] != 2.0 or data["contrast_scale"] != float(scale) or data["p"] != p:
                    raise SystemExit(f"{path.name} is not the run its name says")
                nu = data["nonlinear_fraction"]
                entry["nu"] = nu
                rows = {r["n"]: r for r in data["rows"]}
                use = [GRID] if GRID in rows else [n for n in (16, 32) if n in rows]
                got = {
                    n: {
                        "E": rows[n]["E"],
                        "error": rows[n]["error"],
                        "first": rows[n]["dT1"],
                        "rest": rows[n]["rest"],
                        "F": rows[n]["rest"] / (rows[n]["E"] * nu),
                        "products": rows[n]["products"],
                    }
                    for n in use
                }
                entry["degrees"][p] = {
                    "refused": False,
                    "grids": got,
                    "all_F": {n: r["rest"] / (r["E"] * nu) for n, r in sorted(rows.items())},
                }
                cells.append(
                    " / ".join(f"{g['F']:.2f} ({g['products']}, {g['error']:.2e})" for g in got.values())
                    + ("" if GRID in rows else f" [n = {use}]")
                )
            m = entry["medium"]
            print(
                f"  x{scale:<2d} lam {100 * m['dlambda_over_lambda']:.0f}% mu {100 * m['dmu_over_mu']:.0f}% "
                f"rho {100 * m['drho_over_rho']:.0f}% | alpha x{m['alpha_ratio']:.3f} beta "
                f"x{m['beta_ratio']:.3f} Z_P x{m['p_impedance_ratio']:.2f} | nu {entry['nu']:.4f} | "
                + " | ".join(cells)
            )
            table.append(entry)
    OUT.write_text(json.dumps({"ka_s": 2.0, "grid": GRID, "rows": table}, indent=1))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
