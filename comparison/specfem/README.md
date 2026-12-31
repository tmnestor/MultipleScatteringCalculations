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

## Results

Relative error against the exact solution, from `check_exact.json`; that of the sphere is the error of the scattered field. A time step 'to
zero' is an extrapolation from two steps, the error of the time scheme being of second order.

| Case | Element | Time step | 1.59 Hz | 3.18 Hz | 4.77 Hz |
|---|---|---|---|---|---|
| Two half-spaces, P | 333 m | 0.002 s | 1.8e-04 | 1.2e-03 | 4.0e-03 |
| Two half-spaces, P | 333 m | to zero | 2.1e-06 | 4.8e-05 | 7.6e-04 |
| Two half-spaces, SV | 333 m | 0.002 s | 2.4e-04 | 1.9e-03 | 7.1e-03 |
| Two half-spaces, SV | 333 m | to zero | 1.0e-05 | 3.0e-04 | 2.8e-03 |
| Sphere, boundary at 6 km | 500 m | 0.002 s | 3.0e-03 | 4.2e-03 | 1.5e-02 |
| Sphere, boundary at 6 km | 250 m | 0.002 s | 3.0e-03 | 3.0e-03 | 6.8e-03 |
| Sphere, boundary at 6 km | 250 m | 0.001 s | 2.9e-03 | 1.8e-03 | 2.2e-03 |
| Sphere, boundary at 6 km | 250 m | to zero | 2.9e-03 | 1.7e-03 | 2.2e-03 |
| Sphere, boundary at 8 km | 500 m | 0.004 s | 1.6e-03 | 1.2e-02 | 4.1e-02 |
| Sphere, boundary at 8 km | 250 m | 0.002 s | 3.9e-04 | 2.8e-03 | 9.2e-03 |

- The time step sets most of the error. Without a body, halving it divides the error by about four, and a finer mesh at the same step changes
  little. With the sphere, elements of 500 m are too large at the highest frequency; from 250 m to 188 m the error no longer changes.
- Without a body the two extrapolated errors are at most 0.3 % (SV, the highest frequency) and mostly far smaller.
- With the boundary 6 km from the centre, the sphere keeps an error of 0.3 % at the lowest frequency that neither the mesh nor the step
  changes. With the boundary at 8 km, the same element and the same step it is 0.04 %: the 0.3 % comes from the absorbing boundary.
- The 22 runs took 57 minutes on 8 Graviton3 cores (`check_exact_times.json`).

## Running

    docker build --build-arg PRECISION=double -t specfem-comparison:double comparison/specfem
    python comparison/specfem/make_case.py
    docker run --rm -v "$PWD/comparison/specfem/runs:/runs" specfem-comparison:double \
        bash /comparison/run_case.sh /runs/flat-P_n24_dt4000 /opt/specfem3d
    PYTHONPATH=.:scripts python comparison/specfem/check_exact.py

`run_case.sh` tells Open MPI to use shared memory only. With its default choice every run stopped at the start with a segmentation fault in
the UCX library on the Graviton machine.

The 64-element runs hold about 15 GB of incident wave in memory; the others with the sphere need up to 9 GB.
