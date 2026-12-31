"""Write the input files of the SPECFEM3D cases described in cases.yml.

Run:  python comparison/specfem/make_case.py flat-P sphere uniform      (all their runs; no name: every case)
Each run goes to comparison/specfem/runs/<case>_n<elements>_dt<microseconds>/DATA.
"""

import math
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CASE_KEYS = {
    "description",
    "lower",
    "upper",
    "wave",
    "take_off",
    "body",
    "background",
    "reference",
    "receivers",
    "half_side",
    "arrival",
    "duration",
    "runs",
}
NO_BODY = {
    "centre": [0.0] * 3,
    "half_axes": [1.0] * 3,
    "core": 0.5,
    "dlambda": 0.0,
    "dmu": 0.0,
    "drho": 0.0,
}


def load() -> dict:
    """The cases, checked for missing and unknown keys."""
    path = HERE / "cases.yml"
    config = yaml.safe_load(path.read_text())
    for name, case in config["cases"].items():
        if set(case) != CASE_KEYS:
            wrong = ", ".join(sorted(set(case) ^ CASE_KEYS))
            raise ValueError(
                f"case {name!r}: missing or unknown keys: {wrong}. Where: {path}, cases.{name}. Should look like: the case flat-P, "
                f"with the keys {sorted(CASE_KEYS)}. Fix: add the missing keys to cases.{name} or remove the unknown ones."
            )
        if case["reference"] not in ("exact", "volume-integral"):
            raise ValueError(
                f"case {name!r}: unknown reference {case['reference']!r}. Where: {path}, cases.{name}.reference. Should look like: "
                "reference: exact, or reference: volume-integral. Fix: write one of the two."
            )
    return config


def folder(name: str, elements: int, step: float) -> Path:
    return HERE / "runs" / f"{name}_n{elements}_dt{round(step * 1e6)}"


def resampling(config: dict, step: float) -> int:
    """Time steps between two stored samples of the incident wave. SPECFEM3D multiplies its amplitude by this number."""
    return max(1, round(config["sample_interval"] / step))


def write(config: dict, name: str, elements: int, step: float) -> Path:
    """Write one run's input files and return its folder."""
    case = config["cases"][name]
    side, (nx, ny) = case["half_side"], config["processors"]
    if elements % 2 or elements % nx or elements % ny:
        raise ValueError(
            f"{elements} elements across cannot be shared out. Where: {HERE / 'cases.yml'}, cases.{name}.runs. Should look like: an even "
            f"multiple of the processors {nx} and {ny}, such as {4 * nx * ny}. Fix: change the number of elements."
        )
    run = folder(name, elements, step)
    data = run / "DATA"
    mesh = data / "meshfem3D_files"
    mesh.mkdir(parents=True, exist_ok=True)
    lower, upper = config["media"][case["lower"]], config["media"][case["upper"]]

    fixed = yaml.safe_load((HERE / "par_file.yml").read_text())
    own = {"NPROC": nx * ny, "NSTEP": round(case["duration"] / step), "DT": f"{step:.6f}d0"}
    (data / "Par_file").write_text("".join(f"{k:<31} = {v}\n" for k, v in (fixed | own).items()))

    def material(number: int, m: dict) -> str:
        return f"{number} {m['rho']} {m['alpha']} {m['beta']} 9999. 9999. 0 2\n"

    half = elements // 2
    (mesh / "Mesh_Par_file").write_text(
        f"LATITUDE_MIN = {-side}\nLATITUDE_MAX = {side}\nLONGITUDE_MIN = {-side}\nLONGITUDE_MAX = {side}\n"
        f"DEPTH_BLOCK_KM = {side / 1000.0}\nUTM_PROJECTION_ZONE = 11\nSUPPRESS_UTM_PROJECTION = .true.\n"
        "INTERFACES_FILE = interfaces.dat\nCAVITY_FILE = no_cavity.dat\n"
        f"NEX_XI = {elements}\nNEX_ETA = {elements}\nNPROC_XI = {nx}\nNPROC_ETA = {ny}\n"
        "USE_REGULAR_MESH = .true.\nNDOUBLINGS = 0\nNZ_DOUBLING_1 = 0\nNZ_DOUBLING_2 = 0\n"
        "CREATE_ABAQUS_FILES = .false.\nCREATE_DX_FILES = .false.\nCREATE_VTK_FILES = .false.\nSAVE_MESH_AS_CUBIT = .false.\n"
        "LOCAL_PATH = ./DATABASES_MPI\nTHICKNESS_OF_X_PML = 0.0\nTHICKNESS_OF_Y_PML = 0.0\nTHICKNESS_OF_Z_PML = 0.0\n"
        "NMATERIALS = 2\n" + material(1, lower) + material(2, upper) + "NREGIONS = 2\n"
        f"1 {elements} 1 {elements} 1 {half} 1\n1 {elements} 1 {elements} {half + 1} {elements} 2\n"
    )
    surface = f".true. 2 2 {-side} {-side} {2 * side} {2 * side}\n"
    (mesh / "interfaces.dat").write_text(f"2\n{surface}middle.dat\n{surface}top.dat\n{half}\n{half}\n")
    (mesh / "middle.dat").write_text("0.0\n" * 4)
    (mesh / "top.dat").write_text(f"{side}\n" * 4)

    speed = lower["alpha" if case["wave"] == "p" else "beta"]
    slowness = math.sin(math.radians(case["take_off"])) / speed
    every = resampling(config, step)
    # The top layer has no end (plane_wave.patch), but its nominal top must lie above the mesh: SPECFEM3D gives a point that rounds to
    # just above the nominal top the field at z = 0, without a message.
    (data / "FKMODEL").write_text(
        "NLAYER 2\n"
        f"LAYER 1 {upper['rho']} {upper['alpha']} {upper['beta']} {2 * side}\n"
        f"LAYER 2 {lower['rho']} {lower['alpha']} {lower['beta']} 0.0\n"
        f"INCIDENT_WAVE {case['wave']}\nAZIMUTH 90.0\nTAKE_OFF {case['take_off']}\n"
        f"ORIGIN_WAVEFRONT {-case['arrival'] / slowness:.6f} 0.0 0.0\nORIGIN_TIME 0.0\n"
        f"FREQUENCY_MAX {1.0 / config['pulse_width']}\nFREQUENCY_SAMPLING {1.0 / (step * (every + 0.01)):.6f}\n"
        f"TIME_WINDOW {case['duration']}\nAMPLITUDE 1.0\n"
    )
    body = case["body"] or NO_BODY
    numbers = [
        *body["centre"],
        *body["half_axes"],
        body["core"],
        body["dlambda"],
        body["dmu"],
        body["drho"],
    ]
    (data / "body.txt").write_text(" ".join(f"{v:.9e}" for v in numbers) + "\n")
    # name, network, y, x, elevation (not used), z
    (data / "STATIONS").write_text(
        "".join(
            f"R{i:02d} XX {y} {x} 0.0 {z}\n"
            for i, (x, y, z) in enumerate(config["receivers"][case["receivers"]])
        )
    )
    # read by SPECFEM3D and not used: the incident wave takes the place of a source
    (data / "CMTSOLUTION").write_text(
        "XXXX2011 11 11 11 11 11 11 11 11 11.1 1.1 1.1 1.1 NONE\nevent name: NONE\ntime shift: 0.0\nhalf duration: 0.1\n"
        "latitude: 0.0\nlongitude: 0.0\ndepth: 0.0\n"
        + "".join(f"{m}: 0.0\n" for m in ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"))
    )
    return run


def main() -> None:
    config = load()
    for name in sys.argv[1:] or config["cases"]:
        for elements, step in config["cases"][name]["runs"]:
            print(write(config, name, elements, step).name)


if __name__ == "__main__":
    main()
