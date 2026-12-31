# Comparison with SPECFEM3D

SPECFEM3D Cartesian (<https://github.com/SPECFEM/specfem3d>, GPL 3) is an independent code: spectral elements in the time domain. Before it is
compared with the volume-integral solver of this repository, it is tested here on two problems with exact solutions.

- **Two half-spaces, no body** (`flat-P`, `flat-SV`): an inclined P or SV wave from below, against the exact reflected and transmitted waves.
- **Graded sphere in one medium** (`sphere`, `sphere-far`): the field with the sphere less that without it, against the exact radial solution.

`cases.yml` describes the cases and `par_file.yml` the settings common to all of them.

## Files

| File | Purpose |
|---|---|
| `make_case.py` | writes SPECFEM3D's input files under `runs/` (not tracked) |
| `build.sh`, `Dockerfile` | build SPECFEM3D at one fixed commit, with the patches below |
| `run_case.sh`, `run_all.sh` | run one case; build, run and compare all of them on a rented machine |
| `check_exact.py` | compares the seismograms with the exact solutions and writes a JSON record |
| `model_external_values.F90` | the graded body, in place of the file of that name in SPECFEM3D; GPL 3, as the original |

## Changes to SPECFEM3D

`plane_wave.patch`, in the incident plane wave (`couple_with_injection.f90`):

1. The top layer is a half-space. The published code always puts a free surface on it.
2. The period of the discrete Fourier transform is N steps, not N - 1. The published value stretches the time axis of the incident wave.
3. The time delay of an incident S wave uses the vertical slowness of the S wave. The published code reads the P value, which is not set for an
   incident S wave. It is multiplied by the height of the starting point of the wave front, which is zero here, so that the result does not
   change; but with gfortran 13 the unset value made every S run stop with a floating-point exception.

`regular_mesh.patch`: a tolerance of 1e-25 in the test for cubic elements is below the rounding of double precision, so that a mesh of cubes was
refused. It is now 1e-14 per metre.

## Two traps

- The nominal top of the upper layer must lie above the mesh. When the two were at the same height, spurious waves of 2 to 3 % came from the
  top face, and the S wave was wrong by up to 5 %.
- The absorbing boundary sends part of a scattered wave back. With the boundary 4 km from the centre of the sphere the scattered field was wrong
  by 4.5 % at the lowest frequency, whatever the mesh. The record must end before the reflection reaches the receivers.

## Running

    docker build --build-arg PRECISION=double -t specfem-comparison:double comparison/specfem
    python comparison/specfem/make_case.py
    docker run --rm -v "$PWD/comparison/specfem/runs:/runs" specfem-comparison:double \
        bash /comparison/run_case.sh /runs/flat-P_n24_dt4000 /opt/specfem3d
    PYTHONPATH=.:scripts python comparison/specfem/check_exact.py

The 64-element runs hold about 15 GB of incident wave in memory; the others with the sphere need up to 9 GB.
