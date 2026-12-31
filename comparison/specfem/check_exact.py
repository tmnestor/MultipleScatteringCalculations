"""SPECFEM3D against two exact solutions: plane waves at an interface, and the graded sphere.

The displacement u(t) at each receiver is transformed, U(omega) = sum u exp(i omega t) dt, over the whole record. The incident displacement is
A exp(-((t - t0) / w)^2) / (w sqrt(pi)) at the origin, so that its transform is A exp(-(omega w / 2)^2) exp(i omega t0); A is the number of time
steps between the stored samples of the incident wave, by which SPECFEM3D multiplies it.

- flat-P, flat-SV: the total displacement, against the incident, reflected and transmitted plane waves (``interface_solver.reference_waves``).
- sphere, sphere-far: the displacement with the body less that without (its ``background``), over a record that ends before the absorbing boundary
  sends anything back, against the exact radial solution
  (``crosscheck_graded_sphere.graded_mie_result``).

The error is the root of the summed squares over the receivers and components, over that of the exact field. The time stepping is of
second order, so two runs that differ in the step alone also give the value at step zero, (4 U(dt / 2) - U(dt)) / 3.

Run:  PYTHONPATH=.:scripts python comparison/specfem/check_exact.py [record name, default check_exact]
Reads comparison/specfem/runs, skips what has not been run, writes comparison/specfem/<record name>.json.
"""

import json
import math
import sys
from functools import lru_cache

import numpy as np
from make_case import HERE, folder, load, resampling
from numpy.typing import NDArray

from cubic_scattering import MaterialContrast, ReferenceMedium
from cubic_scattering.interface_solver import reference_waves
from cubic_scattering.sphere_scattering import mie_scattered_displacement

COMPONENTS = ("X", "Y", "Z")


def medium(m: dict) -> ReferenceMedium:
    return ReferenceMedium(m["alpha"], m["beta"], m["rho"])


def receivers(config: dict, name: str) -> NDArray:
    return np.array(config["receivers"][config["cases"][name]["receivers"]], dtype=float)


def incident_spectrum(config: dict, name: str, frequency: float) -> complex:
    omega = 2.0 * math.pi * frequency
    return complex(
        np.exp(
            -((omega * config["pulse_width"] / 2.0) ** 2) + 1j * omega * config["cases"][name]["arrival"]
        )
    )


def spectra(config: dict, name: str, elements: int, step: float) -> NDArray:
    """U at the case's receivers, shape (frequencies, receivers, 3), for an incident displacement of unit amplitude."""
    output = folder(name, elements, step) / "OUTPUT_FILES"
    out = []
    for i in range(len(receivers(config, name))):
        traces = []
        for c in COMPONENTS:
            (path,) = output.glob(f"XX.R{i:02d}.*{c}.semd")
            traces.append(np.loadtxt(path)[:, 1])
        out.append(traces)
    u = np.array(out)  # (receivers, 3, steps)
    omega = 2.0 * math.pi * np.array(config["frequencies"])
    phase = np.exp(1j * omega[:, None] * step * np.arange(u.shape[-1]))
    return np.einsum("rct,ft->frc", u, phase) * step / resampling(config, step)


@lru_cache(maxsize=None)
def exact(name: str) -> NDArray:
    config = load()
    case = config["cases"][name]
    lower, upper = medium(config["media"][case["lower"]]), medium(config["media"][case["upper"]])
    x = receivers(config, name)
    angle = math.radians(case["take_off"])
    out = np.zeros((len(config["frequencies"]), len(x), 3), dtype=complex)
    for f, frequency in enumerate(config["frequencies"]):
        omega = 2.0 * math.pi * frequency
        if case["body"] is None:
            k = omega * math.sin(angle) / (lower.alpha if case["wave"] == "p" else lower.beta)
            waves = reference_waves(k, 0.0, omega, lower, upper, {"p": "P", "sv": "SV"}[case["wave"]])
            points = x[:, [2, 0, 1]]  # the solver's first axis points the way the wave goes
            for in_lower, kvec, state in waves:
                here = points[:, 0] < 0 if in_lower else points[:, 0] >= 0
                field = np.exp(1j * points @ kvec)[:, None] * state[:3]
                out[f] += np.where(here[:, None], field[:, [1, 2, 0]], 0.0)
        else:
            from crosscheck_graded_sphere import graded_mie_result

            body = case["body"]
            radius = body["half_axes"][0]
            contrast = MaterialContrast(body["dlambda"], body["dmu"], body["drho"])
            orders = math.ceil(omega * radius / lower.beta) + 12
            result = graded_mie_result(omega, radius, body["core"] * radius, lower, contrast, orders)
            forward = np.array([math.sin(angle), 0.0, math.cos(angle)])
            across = np.array([math.cos(angle), 0.0, -math.sin(angle)])
            axes = np.array([forward, across, np.cross(forward, across)])
            out[f] = mie_scattered_displacement(result, (x - np.array(body["centre"])) @ axes.T) @ axes
        out[f] *= incident_spectrum(config, name, frequency)
    return out


def errors(got: NDArray, want: NDArray) -> list[float]:
    return [float(np.linalg.norm(g - w) / np.linalg.norm(w)) for g, w in zip(got, want, strict=True)]


def field(config: dict, name: str, elements: int, step: float) -> NDArray:
    """What the exact solution gives: the total field without a body, the scattered field with one."""
    u = spectra(config, name, elements, step)
    background = config["cases"][name]["background"]
    return u if background is None else u - spectra(config, background, elements, step)


def finished(name: str, elements: int, step: float) -> bool:
    return any((folder(name, elements, step) / "OUTPUT_FILES").glob("*.semd"))


def main() -> None:
    config = load()
    rows = []
    for name, case in config["cases"].items():
        if case["reference"] != "exact":
            continue
        done: dict[int, dict[float, NDArray]] = {}
        for elements, step in case["runs"]:
            if finished(name, elements, step) and (
                case["background"] is None or finished(case["background"], elements, step)
            ):
                done.setdefault(elements, {})[step] = field(config, name, elements, step)
        for elements, fields in done.items():
            table = {f"{step:g}": u for step, u in sorted(fields.items(), reverse=True)}
            for step in fields:
                if step / 2 in fields:
                    table["0"] = (4.0 * fields[step / 2] - fields[step]) / 3.0
            for step, u in table.items():
                rows.append(
                    {"case": name, "elements": elements, "step": step, "error": errors(u, exact(name))}
                )
                print(
                    f"{name:11s} {elements:3d} elements, step {step:>6s} s: "
                    + "  ".join(f"{e:.2e}" for e in rows[-1]["error"])
                )
    target = HERE / f"{sys.argv[1] if len(sys.argv) > 1 else 'check_exact'}.json"
    target.write_text(json.dumps({"frequencies_Hz": config["frequencies"], "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
