"""The body across the interface: SPECFEM3D against our volume-integral solver. Nothing exact is known here.

Each code's own error is measured from its own runs, before the two are compared. All are relative to the size of our finest field: the root of
the summed squares over the receivers and components, frequency by frequency.

- *SPECFEM3D.* Its value is that of the finer mesh extrapolated to a time step of zero, (4 U(dt / 2) - U(dt)) / 3. Three changes measure its error:
  the extrapolation itself (step), 333 m elements in place of 250 m (mesh), and a boundary at 12 km in place of 8 km with the same elements and
  step (boundary). The step is extrapolated away, so that the error of the value is taken as mesh + boundary; both are upper estimates, for the
  mesh error is that of the coarser mesh and the boundary error that of the nearer boundary.
- *Ours.* The change from the second finest grid to the finest, times 1 / ((n2 / n1)^4 - 1) for cells of fourth order.

The two agree when they differ by no more than the sum of the two errors.

Run:  PYTHONPATH=.:scripts:comparison/specfem python comparison/specfem/compare_body.py
Reads comparison/specfem/runs and solve_body.json; stores SPECFEM3D's fields in compare_body_fields.json, from which it reads them when the
runs are not there, and writes compare_body.json.
"""

import json

import numpy as np
from check_exact import finished, incident_spectrum, spectra
from make_case import HERE, load
from numpy.typing import NDArray

CASES = ("body", "body-far")
FIELDS = HERE / "compare_body_fields.json"
OUT = HERE / "compare_body.json"


def pairs(u: NDArray) -> list:
    return np.stack([u.real, u.imag], axis=-1).tolist()


def complex_of(v: list) -> NDArray:
    return np.array(v) @ np.array([1.0, 1.0j])


def specfem_fields(config: dict) -> dict[tuple[str, int, float], NDArray]:
    """The scattered displacement (frequencies, receivers, 3) of every run, for an incident wave whose spectrum is one at the origin."""
    out = {}
    for name in CASES:
        case = config["cases"][name]
        for elements, step in case["runs"]:
            if finished(name, elements, step) and finished(case["background"], elements, step):
                u = spectra(config, name, elements, step) - spectra(
                    config, case["background"], elements, step
                )
                pulse = [incident_spectrum(config, name, f) for f in config["frequencies"]]
                out[name, elements, step] = u / np.array(pulse)[:, None, None]
    return out


def our_fields(config: dict) -> dict[int, NDArray]:
    """The scattered displacement (frequencies, receivers, 3) of every grid that has all the frequencies."""
    solutions = json.loads((HERE / "solve_body.json").read_text())["solutions"]
    got = {(s["cells_across"], s["frequency_Hz"]): complex_of(s["displacement"]) for s in solutions}
    grids = sorted({n for n, _ in got})
    return {
        n: np.array([got[n, f] for f in config["frequencies"]])
        for n in grids
        if all((n, f) in got for f in config["frequencies"])
    }


def size(u: NDArray) -> NDArray:
    """The root of the summed squares, frequency by frequency."""
    return np.linalg.norm(u.reshape(len(u), -1), axis=1)


def compare(theirs: dict[tuple[str, int, float], NDArray], ours: dict[int, NDArray]) -> dict:
    """Both codes' own errors, their sum and the difference, relative to our finest field."""
    n1, n2 = sorted(ours)[-2:]
    unit = size(ours[n2])
    fine = max(n for name, n, _ in theirs if name == "body")
    coarse = min(n for name, n, _ in theirs if name == "body")
    small, large = sorted(s for name, n, s in theirs if (name, n) == ("body", fine))
    if not np.isclose(large, 2 * small):
        raise ValueError(
            f"compare_body: the finer mesh needs a time step and its half, not {large} and {small}."
        )
    (far,) = [key for key in theirs if key[0] == "body-far"]
    value = (4.0 * theirs["body", fine, small] - theirs["body", fine, large]) / 3.0
    step = size(value - theirs["body", fine, small]) / unit
    mesh = size(theirs["body", fine, large] - theirs["body", coarse, large]) / unit
    boundary = size(theirs[far] - theirs["body", coarse, large]) / unit
    own = size(ours[n2] - ours[n1]) / unit / ((n2 / n1) ** 4 - 1.0)
    difference = size(value - ours[n2]) / unit
    allowed = mesh + boundary + own
    return {
        "grids": [n1, n2],
        "specfem_step_extrapolated_away": step.tolist(),
        "specfem_mesh": mesh.tolist(),
        "specfem_boundary": boundary.tolist(),
        "ours": own.tolist(),
        "allowed": allowed.tolist(),
        "difference": difference.tolist(),
        "difference_by_receiver": (
            np.linalg.norm(value - ours[n2], axis=2) / np.linalg.norm(ours[n2], axis=2)
        ).tolist(),
        "agree": (difference <= allowed).tolist(),
    }


def main() -> None:
    config = load()
    theirs = specfem_fields(config)
    if theirs:
        rows = [
            {"case": c, "elements": n, "step": s, "displacement": pairs(u)}
            for (c, n, s), u in theirs.items()
        ]
        FIELDS.write_text(json.dumps({"frequencies_Hz": config["frequencies"], "runs": rows}) + "\n")
    else:
        rows = json.loads(FIELDS.read_text())["runs"]
        theirs = {(r["case"], r["elements"], r["step"]): complex_of(r["displacement"]) for r in rows}
    ours = our_fields(config)
    finest = ours[max(ours)]
    for key, u in theirs.items():
        print(
            f"{key[0]:9s} {key[1]:3d} elements, step {key[2]:g} s, against our finest: ",
            size(u - finest) / size(finest),
        )
    result = compare(theirs, ours)
    for name, value in result.items():
        print(
            f"{name:32s}",
            np.array2string(np.array(value), precision=5) if name != "difference_by_receiver" else "",
        )
    OUT.write_text(json.dumps({"frequencies_Hz": config["frequencies"], **result}, indent=1) + "\n")


if __name__ == "__main__":
    main()
