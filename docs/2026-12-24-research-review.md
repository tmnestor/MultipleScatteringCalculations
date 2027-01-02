# Research review: ideas, contributions, evidence and direction

24 December 2026, with Section 17 added on 26 December. A working note, not a paper. Sections 1 to 16 are
the review; Section 17 is a plan for turning the papers into three.

This note answers three questions about the research programme in this repository, records the evidence
behind each answer and sets out where the work could go next. It is written to be read on its own: a
reader who has seen nothing else should be able to find the sources, rerun the checks and take up any of
the directions.

The three questions:

1. What are the big ideas explored here?
2. What are the author's research contributions to them?
3. What are three ways to improve or extend the research?

One correction shapes the whole note. A first reading of the repository tells the story as a thesis of
1996 followed by papers and code in 2026, with Mathematica as the checking side. That is the wrong way
round. Most of the original ideas were worked out in Mathematica notebooks: the author's own archive of
2001 to 2019, which is kept outside this repository, and the repository's notebooks of 2026, most of
which were derived first and cross-checked in Python afterwards. Section 6 traces each idea to its
notebook, with dates.

## Contents

1. How statements are marked
2. The programme in brief
3. The history: thesis, notebooks, repository
4. Where everything lives
5. The big ideas
6. Provenance: each idea traced to its notebook
7. The contributions, calibrated against prior art
8. The evidence
9. What is not established
10. Three directions
11. Literature to add
12. Smaller items that protect the record
13. How to rerun the checks
14. Glossary
15. References
16. Appendix: the archive notebooks and their dates
17. From the record to three papers

## 1. How statements are marked

A review is only as good as the basis of each statement, so tables carry a column headed 'Basis' with one
of the five words below, and prose says which applies wherever it matters.

| Basis | Meaning |
| --- | --- |
| checked | Rerun, re-derived or read from the primary source during this review |
| record | Read from a data file stored in the repository, not rerun |
| paper | Taken from the text of a paper, report or the thesis, not rerun |
| search | A reference located by a literature search during this review; not read in full unless said |
| memory | A reference given from memory; to be verified before it is cited anywhere |

Nothing in this note has been through peer review, and the note itself has not been checked by anyone
but its writer. Section 9 lists what is not established.

## 2. The programme in brief

**The problem.** Elastic waves in an Earth that is layered to a first approximation and laterally
heterogeneous in detail. The layered part, the *reference medium*, is solved exactly by Kennett's
reflection and transmission matrices. What is left, the *residual medium* (the departures δρ of the
density and δc of the stiffness from the reference), scatters the reference field. The displacement u
then satisfies a volume integral equation of Lippmann–Schwinger type,

```text
u_i(x) = u0_i(x) + ω² ∫ G_ij(x, x') δρ(x') u_j(x') dx'
                 −  ∫ ∂'_k G_in(x, x') δc_nklj(x') ∂'_l u_j(x') dx'
```

where G is the Green's tensor of the reference medium, u0 the field in the reference medium alone and ω
the angular frequency. This is the form in which the notebooks of 2007 and 2011 write it.

**The discretisation.** The heterogeneous region is divided into a regular lattice of cubic cells
(*voxels*). Each cell is represented by a *single-site T-matrix*, the map from the field incident on the
cell to the sources it radiates when it is alone in the reference medium, and the cells are coupled
through integrals of G. The resulting linear system is the Foldy–Lax system, solved by iteration.

**The three questions the work keeps returning to.**

- How to apply the coupling quickly: plane waves, the fast Fourier transform and sweeps in depth.
- How to represent one cell: its interaction with itself, in closed form.
- How accurate the answer is: an error known before the solve.

**The aim is deterministic.** The target is the response of one given Earth model, a layered background
with lateral heterogeneity, computed to a known accuracy over a band of frequencies. It is not a
statistical theory of random media.

## 3. The history: thesis, notebooks, repository

The work has three periods, and the notebooks join them.

### 3.1 The thesis (1996)

A PhD thesis of the Australian National University, 1996, which sets out to extend Kennett's
reflection and transmission matrix method to laterally heterogeneous media. The heterogeneity is
two-dimensional and the wavefield spreads in three dimensions (a 2½-D model). Its chapters, from its
table of contents (basis: checked):

| Chapter | Subject | Idea it introduces |
| --- | --- | --- |
| 1 | Introduction | Reference model and residual model; the scattered field as a lattice of radiating multipoles |
| 2 | Representation theory | Reciprocity, the representation theorems, the Lippmann–Schwinger equation |
| 3 | Representations of the Green's tensor | Splitting in depth (z) and laterally (x); lattice propagators applied by FFT |
| 4 | Representations of the coupling matrix | Two-centred expansion; an effective point scatterer, with the near-field singularity evaluated and the scattering series summed at a point; the matrix Lippmann–Schwinger equation |
| 5 | Multiple scattering formulations | The standard splitting and a recursive Riccati algorithm; a splitting based on forward scattering |
| 6 | Variational iterative methods | Schwinger–Levine approximations, a variational summation formula, GMRES and its preconditioned form |
| 7 | Surface waves | Elastodynamic Jost solutions; surface waves as residues at poles |

The thesis's programs are in `PhD_fortran_code/` (73 files). Chapter 7 was left unfinished: the thesis
records that the calculation of the surface-wave pole positions was the obstacle.

### 3.2 The notebook years (2001 to 2019)

After the thesis the work continued in Mathematica, outside any repository and without publication. The
closing statement of each of the four live papers dates the notebook library from 1992. The dates below
come from the notebooks themselves (Section 3.4 explains how, and the limits).

| Period | What the notebooks hold | Notebooks | Basis |
| --- | --- | --- | --- |
| 1994 | Six notebooks in the pre-1996 format, in a folder named for a wave-propagation research centre; by their names they are course material and they were not read. They show Mathematica in use during the PhD | `CWP Notebooks/*.ma` | checked (dates and names only) |
| January 2001 | The thesis carried on: a Cartesian T-matrix with P to P, P to S, S to P and S to S blocks on an 8 by 8 lattice of cylinders at a quarter-wavelength spacing; first-order (Born) scattering; the Riccati sweeps for the total field; an adjoint; a GMRES routine | `Ctmat2.nb`, `CTmatCartesian.nb`, `CT_Iterative.nb`, `BornScat.nb`, `TotalFieldRiccati.nb`, `TotalFieldRiccatiSuperMat.nb`, `TotalFieldAdjoint.nb`, `PSCyclScat.nb`, `gmres.m` | checked (two opened; file dates) |
| 2002 to 2006 | Two-dimensional multiple scattering by T-matrices of cylinders on a 9 by 9 lattice; the Riccati equation for the scattered field | `2D_MS_Tmat.nb` (August 2002), `ScatfieldRiccati3.nb` (April 2006) | checked (one opened; file dates) |
| 2007 | **The step to three dimensions**: the scattering source term written out in Cartesian components; a pseudospectral random medium | `3D Cartesian Scattering Equations.nb` (10 July 2007), `Pseudospectral Random Medium.nb`, `CartesianDisplacementStress.nb` | checked (one opened; file dates) |
| March to September 2011 | **The burst in which the cube's integrals were first done.** The near field of the Green's tensor; integrals over the cube; the moments of the Green's tensor, already ordered by power of the frequency; fluxes through the cube's faces; the block system at the cell centre begun. Also a singular volume integral, two-dimensional spectral coupling, an iteration summed by Padé approximants and a Runge–Kutta Riccati march | `NearFieldGreensTensor.nb`, `CubeInt.nb`, `QMat.nb`, `MMat.nb`, `GreensTensorMoments.nb`, `GDerivatives.nb`, `CubeSurfaceFluxInt.nb`, `A33.nb`; `SingularIntegralEvaluation.nb`, `2D CARTESIAN Spectral Coupling.nb`, `IterativeMS_cyl_harmonics.nb`, `ScatfieldRiccati2.nb` | checked (cell edit times; a file date for one) |
| 2012 to 2013 | The block system completed and its static inverse found; the symmetry pattern of the 27 by 27 inverse (12 to 14 January 2013); moments reduced to faces; tensor products on the cube and on the sphere; the Green's tensor in a tetrahedron | `A33.nb`, `A33Static.nb`, `SymmetriesOfA33Inv.nb`, `MomentIntegralsOnACube.nb`, `Pmat.nb`, `TensorProductOnCube.nb`, `GreensTensorMoments3.nb`, `CartesianTensorMomentsOnSphere.nb`, `GreensTensorInTetrahedron.nb` | checked (cell edit times) |
| 2014 to 2015 | Later versions of the inverse; the assembled moments; Sommerfeld integrals for layered media; a fast multipole experiment and a quadtree; the cube's moments in the Fourier domain as a power series in the wavenumber times the cell size | `A33InvVersion2.nb`, `A33InvVersion3.nb`, `GreensTensorMoments6.nb`, `SommerfeldIntegrals.nb`, `MyFastMultipole.nb`, `QuadTree.nb`, `FourierSpaceGreensTensorMomentsOverCube.nb` | checked (cell edit times) |
| 2016 | The static moment in closed form with the 9 by 9 block assembled (13 June 2016); derivative operators on solid harmonics; the acoustic T-matrix of a sphere and the acoustic analogue of the block system; a sphere built of cubes; a scattering paper drafted in notebook form | `GreensTensorMoments8.nb`, `SolidHarmonicDerivativeOperators.nb`, `MyRecursiveHarmonicDerivatives.nb`, `Acoustic_Tmatrix_Of_Sphere.nb`, `AcousticSystem.nb`, `GridExperiments.nb`, `GreensTensorScatteringPaper_Old.nb` | checked (cell edit times) |
| October 2019 | The paper notebook taken up again, with the 9 by 9 block in closed form | `GreensTensorScatteringPaper.nb`, `Green3D.nb`, `_GreensTensor10.nb`, `GreensTensorMoments7.nb` | checked (cell edit times) |

The Green's tensor archive alone records about 36,200 cell edits: 10,967 in 2011, 2,312 in 2012, 14,271
in 2013, 75 in 2014, 1,014 in 2015, 5,607 in 2016, 2 in 2017 and 1,983 in 2019 (basis: record,
`scripts/survey_notebook_dates.json`). The work was done in three bursts, 2011, 2013 and 2016, with a
return in 2019.

### 3.3 The repository (2026)

The repository begins on 2 March 2026 and holds 1,110 commits to 24 December 2026 (basis: checked). The
table follows the dates on which its notebook sources were first committed (290 tracked files in
`Mathematica/`).

| Month | Notebook work first committed | What followed in Python and LaTeX |
| --- | --- | --- |
| March | The Rayleigh-regime T-matrix of a cube with the full Green's tensor; Mie comparisons; Eshelby derivations for the sphere and the tetrahedron | The thesis's programs ported; `cubic_scattering/effective_contrasts.py` (7 March, three days before its notebook twin `CubeAnalytic.wl`) |
| April | Three archive notebooks brought in on 8 April (`A33Static.nb`, `GreensTensorMoments.nb`, `GreensTensorScatteringPaper_Old.nb`); the 27-component Galerkin cube; the propagators between neighbouring voxels, with their master integrals; Mie asymptotics | The cells and propagators implemented in the package |
| June | Sums over a plane of the lattice (direct, Ewald, Kambe); the thesis's interface reflection and transmission; spherical T-matrices | The periodic slab solver and a first paper on point against Galerkin single sites, since archived |
| July | One notebook | Reports on the sum within a plane and on a multiscale background (26 July) |
| September | The nine-component cell from first principles (15 September); the moment engine transcribed from the archive and checked against it (16 September); the first-order wave equation in depth for the displacement and traction (17 September); Mie spherical waves (19 September); second-order Born scattering (25 September); **the continuum-limit series, in which the error law was derived** (27 to 29 September); the radial equations of a graded sphere (29 September); the graded voxel (30 September) | Cross-check scripts from 28 September; `graded_voxel/blocks.py` 29 September; the continuum-limit paper begun 28 September |
| October | The projection error of the medium (1 October); master integrals (1 October); the wave factor and the three-dimensional factors (2 to 4 October); a forty-digit reference for touching cells (4 October); the low-frequency series of the graded sphere (5 October); **the static image at a welded interface** and its corner moments (10 October), with the terms of order ω² (11 October) and ω⁴ (13 October); equal accuracy (30 October) | The Coupling paper (4 October), the Legendre paper (7 October), the Error paper (9 October), the Interface paper (11 October) |
| November | None new | The three-dimensional error law measured; the slab solver corrected (11 November); results restated |
| December | Stored error sequences for the registry of orders (21 December) | Every order in the papers computed from stored errors |

### 3.4 How the notebooks were dated, and the limits

A notebook is plain text. Each cell records the times at which it was changed, in seconds since
1 January 1900. The earliest and latest of these date the work inside a notebook independently of the
file's own date. `scripts/survey_notebook_dates.py` reads them without a kernel and writes
`scripts/survey_notebook_dates.json`: 205 notebooks in three folders, 118 of them with cell times.

Three limits apply.

- **The oldest notebooks record no cell times.** For them the only date is the file's, which is the date
  it was last saved or copied. The January 2001 dates are therefore upper bounds: the content may be
  older, and some of it may date from the PhD.
- **Outlines, not full readings.** The 62 notebooks of the Green's tensor archive and 26 of the wider
  folder were outlined (dates, headings, the symbols each defines most often); the rest were dated only.
  Eleven were opened and read in part. No notebook was evaluated.
- **The archive is unpublished.** It records the history of the ideas. It does not establish priority in
  the literature, and nothing in this note should be read as a claim that it does.

Three notebooks of the archive folder are downloaded tutorials and not the author's work
(`TensorAnalysis.nb`, `Vector.nb`, `KroneckerCalculations.nb`). The wider folder holds many more
downloaded notebooks and textbook material, which is why edit counts are quoted only for the Green's
tensor archive.

## 4. Where everything lives

| Location | What it holds |
| --- | --- |
| `LatexPDFs/` | The papers and reports. `LatexPDFs/README.md` is the index, with the status of each document and a list headed 'Withdrawn or corrected results' that should be read before any older number is relied on |
| `LatexPDFs/PolynomialVoxelError/` | The Error paper: the error of polynomial voxels, and its supplement |
| `LatexPDFs/archive/LegendreCellTMatrix/` (archived 28 December) | The Legendre paper: the single-site T-matrix of a Legendre cell in closed form |
| `LatexPDFs/archive/ExactCouplingIntegrals/` (archived 28 December) | The Coupling paper: the coupling integrals of polynomial cubes in closed form |
| `LatexPDFs/InterfaceCouplingIntegrals/` | The Interface paper: coupling integrals at a welded elastic interface |
| `LatexPDFs/reports/` | Thirteen technical reports of the stratified-background work |
| `LatexPDFs/archive/` | Material taken out of papers and kept as a record |
| `Mathematica/` | The repository's notebooks: about 170 `.wl` scripts, 53 `.nb` notebooks and 60 stored results. The derivation layer |
| `cubic_scattering/` | The Python package: about 48,100 lines, with about 29,700 lines of tests |
| `scripts/` | About 320 scripts (about 77,000 lines): `gate_*.py` are pass or fail checks, `measure_*.py` measurements, `crosscheck_*.py` comparisons with the notebooks, `derive_*.py` symbolic derivations in Python. About 260 data files sit beside the scripts that wrote them |
| `PhD_fortran_code/` | The thesis's programs, and the Kennett reflectivity package in `PhD_fortran_code/Kennett_Reflectivity/` |
| `docs/` | Working notes, this one among them |
| `envs/seismic.yml` | The conda environment in which everything is run |
| `~/Documents/WaveTheory-Research/MathematicaSourceCode/` | The wider notebook folder, 2001 to 2013, outside the repository |
| `~/Documents/WaveTheory-Research/MathematicaSourceCode/GreensTensorCalculations/` | The Green's tensor archive, 2011 to 2019, outside the repository: 62 notebooks |
| `~/Documents/WaveTheory-Research/MathematicaSourceCode/SphericalProblems/` | Notebooks on spherical problems, 2011 to 2016: 25 notebooks |
| `~/Documents/PersonalAdmin/Thesis_Recompiled_2026/` | The thesis: the 1996 original and the edition recompiled in 2026 |

The package also imports `GlobalMatrix` (the Green's function of the stratified reference), which is not
in this repository.

## 5. The big ideas

Six ideas run through the work. Each is given with where it first appears and what it has become.

**1. Solve the layered Earth exactly and sum only the lateral variation.** The thesis divides the model
into a reference that Kennett's method solves exactly and a residual that scatters (thesis, chapters 1
and 2). Everything since keeps this division. It is why the reference Green's tensor is available as up-
and down-going plane waves, not as a table, and why the Interface paper exists.

**2. Let plane waves carry the coupling.** The Green's tensor is split in depth and laterally, and each
part becomes a lattice propagator applied by FFT (thesis, chapter 3). Sweeping in depth turns the
coupling into a Riccati recursion (chapter 5). The thesis reads first-order scattering as one step of a
Jacobi iteration and the screen approximation as one sweep of a Gauss–Seidel iteration, and uses the
sweep as a preconditioner. In 2026 the swept quantity was identified as the Dirichlet-to-Neumann map
(the impedance), which stays usable where mode amplitudes overflow (report
`FirstOrderContrastOperator`).

**3. Give each cell its interaction with itself in closed form.** The thesis evaluates the near-field
singularity of an effective point scatterer and sums the scattering series at that point (chapter 4,
section 4.3). The notebooks of 2011 to 2016 do the same for a cube in three dimensions with the full
elastic Green's tensor: the moments of the tensor over the cube, a block system for the displacement and
its first and second gradients at the centre, and a closed-form inverse by the cube's symmetry. The
Legendre paper of 2026 is the Galerkin form of the same idea, with every power of the frequency exact.

**4. The error of a cell scheme is a projection error, known before the solve.** A cell holds the
medium in one basis and the field in another, and the error is what those bases cannot represent. On a
layer of voxels the order is min(2p+2, 2r+2) for a field of degree p and a medium of degree r, with
constants in closed form. In three dimensions the error of the far field is the sum of two terms, both
computed without solving. This is the idea of the continuum-limit notebooks of September and October
2026 and of the Error paper.

**5. Do the singular integrals once, exactly, as a series in the frequency.** A coupling integral
between cells that touch is singular, but as a power series in the wavenumber its coefficients are
numbers that depend on neither the frequency, the cell size nor the medium. The 2011 notebooks already
order the cube's moments by power of the frequency. The Coupling and Interface papers of 2026 evaluate
the coefficients stably and extend them to a welded interface, so a sweep over frequencies integrates
nothing.

**6. Exact arbiters, and reversals recorded.** Every scheme is judged against something exact: the layer
that a slab of cubes is, the Mie sphere, a graded sphere solved through its radial equations, references
at forty digits and an independent implementation in the other language. When an arbiter overturns a
result the reversal is written down (`LatexPDFs/README.md`). This is a method more than a result, and
it is the reason the later numbers can be trusted more than the earlier ones.

## 6. Provenance: each idea traced to its notebook

### 6.1 The path an idea takes

```mermaid
flowchart LR
    T["Thesis, 1996<br/>layered reference, lattice propagators,<br/>Riccati sweeps, self term of a point"]
    A["Archive notebooks, 2001 to 2019<br/>three dimensions, cube moments,<br/>block system, its inverse"]
    N["Repository notebooks, 2026<br/>moment engine, continuum limit,<br/>interface image"]
    P["Python package and scripts<br/>cross-checks and measurements"]
    L["Papers and reports"]
    T ==> A
    A ==> N
    N ==> P
    N ==> L
    P ==> L
    T ==> P
```

The diagram shows the usual order. An idea is first worked out in a notebook, is transcribed or rederived
in a repository notebook, is checked by an independent Python implementation and only then is written
into a paper. The arrow from the thesis to the Python package is the port of the thesis's programs.

### 6.2 Ideas whose first trace is older than the repository

Each row gives the earliest source found, the notebooks that carried the idea on and what it became in
2026. Dates in brackets are spans of cell edit times unless marked as file dates.

| Idea | Earliest source found | Carried on in | What it became in 2026 |
| --- | --- | --- | --- |
| Reference and residual; a lattice of scatterers with T-matrices | Thesis, chapters 1, 2 and 4 | `Ctmat2.nb`, `CTmatCartesian.nb`, `CT_Iterative.nb` (file dates January 2001); `2D_MS_Tmat.nb` (file date August 2002) | The package's Foldy–Lax solvers; `ThesisInterfaceRT.wl` (June) |
| Sweeps in depth as a Riccati recursion | Thesis, chapter 5 | `TotalFieldRiccati.nb`, `TotalFieldRiccatiSuperMat.nb` (file dates January 2001); `ScatfieldRiccati3.nb` (file date April 2006); `ScatfieldRiccati2.nb` (May 2011, a fourth-order Runge–Kutta march) | `MatrixVectorWaveEquation.wl` (17 September); reports `FirstOrderContrastOperator` and `DirectionalSweepSolver` |
| Summing the scattering series: variational and Padé summation, GMRES | Thesis, chapter 6 | `gmres.m` (file date January 2001); `IterativeMS_cyl_harmonics.nb` (file date April 2011) | The package's Krylov solvers |
| The scattering equations in three Cartesian dimensions | `3D Cartesian Scattering Equations.nb` (file date 10 July 2007) | The whole 2011 archive | Every voxel solver |
| Near-field terms of the Green's tensor | `NearFieldGreensTensor.nb` (March to July 2011) | `NearFieldCorrectionsOfTheGreen'sTensor.nb` (April to July 2011) | `NearField_Verification.nb` (March); `CubeT9FromFirstPrinciples.wl` (15 September); the Error paper's exact single site |
| Integrals of the Green's tensor over a cube in closed form | `CubeInt.nb` (March to July 2011); `GreensTensorMoments.nb` (8 to 30 July 2011) | `QMat.nb`, `MMat.nb` (July to August 2011); `Pmat.nb` (2011, 2013); `GreensTensorMoments3.nb` (8,576 edits in 2013); `GreensTensorMoments6.nb` (to September 2014); `GreensTensorMoments8.nb` (13 June 2016) | `CubeMomentCore.wl` and the six moment notebooks, checked against the archive by `CubeMomentArchiveCheck.wl` (16 September); the Legendre paper's self block on six constants |
| The block system at the cell centre for the displacement and its first and second gradients, split by parity and solved by a Schur complement | `A33.nb` (August 2011 to July 2012) | `A33Static.nb` (2011 to 2013); `InvserseOfA33.nb` (2013 to 2016); `AcousticSystem.nb` (July 2016, the acoustic analogue) | `CubeA22Block.wl`, `CubeA33Assemble.wl`, `CubeA33BlockStructure.wl` (September): the nine-component and 27-component cells; the Legendre paper cites the notebook for this structure |
| The inverse in closed form by the cube's symmetry | `SymmetriesOfA33Inv.nb` (12 to 14 January 2013, 6,101 edits) | `A33InvVersion2.nb`, `A33InvVersion3.nb` (to May 2014) | `CubeT27CommutantBlocks.wl` (September); the reduction on the irreducible representations of the cube group in `scripts/derive_legendre_cell_dynamic.py`; the Legendre paper's blocks of at most four |
| The moments as a series in the frequency | `QMat.nb`, `MMat.nb`, `GreensTensorMoments.nb` (July 2011), which hold each moment as terms of successive order | `FourierSpaceGreensTensorMomentsOverCube.nb` (2011 to January 2015), a series through the seventh power of the wavenumber times the cell size | `InterVoxelPropagatorDynamic.wl`, `InterVoxelPropagatorOmega6.wl` (April); `CubeA33DynamicSweep.wl` (September); the series of the Legendre and Coupling papers |
| Volume integrals reduced to the cube's faces by the divergence theorem | `CubeSurfaceFluxInt.nb` (April 2011, taken up June 2013) | `MomentIntegralsOnACube.nb` (2013) | `SurfaceMasterIntegrals.nb` (April); `GradedVoxel_MasterIntegrals.wl` (1 October); the reductions from volume to face to edge in the Legendre and Coupling papers |
| A sphere built of cubes, judged against the exact sphere | `SphericalProblems/` (2011 to 2016); `Acoustic_Tmatrix_Of_Sphere.nb`, `GridExperiments.nb` (June to July 2016) | None found between 2016 and 2026 | `MieSphericalWaves.wl` (19 September); `TakeuchiSaito.wl` and `ContinuumLimit_GradedSphere.wl` (29 September); the sphere sections of the Error and Coupling papers |
| Green's functions of layered media by integrals over the lateral wavenumber | `SommerfeldIntegrals.nb` (9 to 13 January 2015) | None found | `StaticInterfaceImage.wl` and the Interface paper |
| Trees and fast multipole sums | `QuadTree.nb`, `MyFastMultipole.nb` (12 January 2015) | None found | `AdaptiveOctree_*.wl` (October); the Error paper's verdict that an octree saves cells and not time |
| A laterally varying layer as coupling between plane waves, with reflection and transmission matrices | Thesis, chapters 3 and 5 | `Pseudospectral Random Medium.nb` (file date August 2007); `2D CARTESIAN Spectral Coupling.nb` (April 2011); `SpectralCouplingMatrices.nb`, `Pseudospectral2.nb` (July 2013). Judged by the symbols they define; not opened | The `IntraPlane*` notebooks (June); reports `EwaldIntraPlanePropagator`, `IntraPlaneSpectralSweep` and `StratifiedComposition` |

### 6.3 Ideas first derived in the repository's notebooks of 2026

The error law has no trace in the archive that this review found. It was derived in a numbered series of
notebooks over three days, each one a step, and only afterwards checked in Python and written up.

The fourth column names a Python check only where this review confirmed that the script exists; elsewhere
it points to the Error paper's own table of evidence, which lists each result with what supports it.

| Idea | Notebook | First committed | Checked in Python by | Paper |
| --- | --- | --- | --- | --- |
| The exact continuous layer as the arbiter | `ContinuumLimit_Reference.wl` (notebook 1) | 27 September | Error paper, table of evidence | Error |
| The tiling identity: the form factor of a cube vanishes on the reciprocal lattice, so a layer of cubes is the layer | `ContinuumLimit_AveragedSums.wl` (notebook 3) | 27 September | Error paper, table of evidence | Error |
| The point-matching constants, +(kd)²/8 in reflection and −(kd)²/24 in transmission | `ContinuumLimit_ErrorConstant.wl` (notebook 6) | 28 September | Error paper, table of evidence | Error |
| A voxel carrying the first moment of the field is of fourth order, with error −(kd)⁴/720 | `ContinuumLimit_FourthOrder.wl`, `ContinuumLimit_FourthOrderError.wl` (notebooks 7 and 10) | 28 September | `scripts/crosscheck_first_moment_voxel.py` (28 September) | Error |
| The three-dimensional voxel reduces exactly to the one-dimensional scheme on a layer | `ContinuumLimit_Reduction3D.wl` (notebook 8) | 28 September | A second notebook, `GradedVoxel_LayerReduction.wl` (30 September) | Error |
| Oblique incidence, incident S waves and a stratified layer | `ContinuumLimit_Oblique.wl`, `ContinuumLimit_IncidentS.wl`, `ContinuumLimit_Heterogeneous.wl` (notebooks 9, 12, 13) | 28 September | Error paper, table of evidence | Error |
| Order 2p+2 at any degree, with the general constant | `ContinuumLimit_SecondMoment.wl` (notebook 14) | 29 September | `scripts/crosscheck_second_moment_voxel.py` (29 September) | Error |
| The rule min(2p+2, 2r+2) when the medium varies inside a cell | `ContinuumLimit_GradedContrast.wl` (notebook 15) | 29 September | `scripts/crosscheck_graded_contrast.py` | Error |
| The exact graded sphere | `ContinuumLimit_GradedSphere.wl` (notebook 16), `TakeuchiSaito.wl` | 29 September | `scripts/crosscheck_graded_sphere.py` | Error, Coupling |
| The error at second order in the contrast is the relative projection error of the medium | `ContinuumLimit_LayerDefect.wl` | 1 October | Error paper, table of evidence | Error |
| The factor of the second term in three dimensions, and the wave's own part in it | `AdaptiveOctree_WaveFactor.wl` (2 October), `AdaptiveOctree_T2Factor.wl`, `AdaptiveOctree_F3.wl`, `AdaptiveOctree_F3Linear.wl` (4 October) | October | `scripts/measure_t2_law_3d.py`, `scripts/measure_f3_closed_form.py` | Error |
| A forty-digit reference for cells that touch at a corner or an edge | `GradedVoxel_CornerReference.wl` | 4 October | `cubic_scattering/graded_voxel/blocks.py` | Coupling |
| The exact low-frequency series of the graded sphere | `GradedSphere_LowFrequency.wl` | 5 October | The series solves of the Coupling paper | Coupling |
| The static image of a point force at a welded interface, and its corner moments | `StaticInterfaceImage.wl`, `ImageCornerMoments.wl`, `StaticImageSpace.wl`, `StaticInterfaceTransmission.wl` | 10 October | `cubic_scattering/image_moments.py`, `cubic_scattering/interface_image.py` (10 October) | Interface |
| The terms of order ω² and ω⁴ at the interface | `InterfaceOmega2.wl` (11 October), `InterfaceOmega4.wl` (13 October) | October | The Interface paper's own checks | Interface |

### 6.4 What the notebooks were seen to contain

These are the passages read at first hand. Formulae are from plain-text renderings of the notebooks,
which can drop brackets and radicals, so each should be confirmed in the front end before it is quoted.

- **`GreensTensorMoments.nb` (July 2011).** The integral of 1/r over a cube of side Δ is given as
  −½ Δ² (π + 6 ln(2 − √3)), which is Δ² (3 ln(2 + √3) − π/2), about 2.38008 Δ². The constants π and
  ln(2 + √3) are two of the six on which the Legendre paper's self block is built.
- **`A33Static.nb` (2011 to 2013), under the heading 'The Basic System'.** Six moments of the Green's
  tensor about the cell centre are defined (called G, K, N, M, P and Q: the tensor and its first, second
  and third derivatives integrated against 1, one coordinate or two). Three coupled equations follow, for
  the displacement, its first gradients and its second gradients at the centre, with blocks named A11,
  A13, A22, A31 and A33. The first gradients form a block of their own (A22, 9 by 9); the displacement
  couples only to the second gradients (A33, 27 by 27) and follows from a Schur complement,
  u = (A11 − A13 A33⁻¹ A31)⁻¹ applied to the incident field and its second gradients.
- **`SymmetriesOfA33Inv.nb` (12 to 14 January 2013).** The 27 by 27 matrix is written as a pattern of
  16 distinct symbols occupying 183 of its 729 places: the cube's symmetry leaves 16 numbers to find.
- **`MomentIntegralsOnACube.nb` (2013).** The integral over the cell of the second derivatives of a
  power of the distance is turned into an integral over the cell's surface, and the components of the
  isotropic tensors of rank four and six are sorted by how many indices coincide.
- **`CubeSurfaceFluxInt.nb` (2011, 2013), under the words 'The Cube Case'.** The strain constant of the
  cube in closed form, in the Lamé constants, π and √3.
- **`FourierSpaceGreensTensorMomentsOverCube.nb` (2011 to 2015).** A moment of the cube computed in the
  wavenumber domain as a power series through the seventh power of the wavenumber times the cell size,
  with alternate terms real and imaginary: the propagating part of the spectrum, term by term.
- **`GreensTensorMoments8.nb` (13 June 2016).** The static moment of the second derivatives of the
  Green's tensor over the cube, in closed form, and the 9 by 9 block assembled from it. Its component
  with all four indices equal is −[πμ + √3(λ + μ)] / [3πμ(λ + 2μ)].
- **`GreensTensorScatteringPaper.nb` (edits of 2011, 2013, 2016 and 2019).** The same 9 by 9 block with
  entries in π and √3; worked through by hand here, its all-equal component agrees with the 2016 value
  above.
- **`3D Cartesian Scattering Equations.nb` (file date 10 July 2007).** The source term of the integral
  equation of Section 2 written out component by component in three Cartesian dimensions.
- **`Ctmat2.nb` (file date January 2001) and `2D_MS_Tmat.nb` (file date August 2002).** Lattices of
  cylinders, 8 by 8 and 9 by 9, each with a T-matrix: the 2½-D geometry of the thesis.

### 6.5 How the repository acknowledges the notebooks

- The headers of the September notebooks say that they transcribe the archive: `CubeMomentCore.wl` takes
  the basic system from `A33.nb`; `CubeA33Assemble.wl` takes its assembly from
  `GreensTensorMoments6.nb`; `CubeMomentArchiveCheck.wl` checks the new moment engine against that
  notebook and notes that the archive is not distributed with the repository.
- The Legendre paper credits an unpublished notebook of 2011 to 2012 for the split by parity, the Schur
  complement and the closed-form static inverse, found there for the cell with derived strain.
- The closing statement of each live paper says that the work builds on the thesis's programs and on a
  library of notebooks developed since 1992.
- The Error paper names the continuum-limit notebooks as the source of every numerical value in its
  layer sections. It does not cite the archive.
- The repository's top-level README calls the Wolfram Language files the symbolic derivations and the
  high-precision references, and the `crosscheck_*.py` scripts the comparisons against the notebooks.

### 6.6 Where the derivation was not in a notebook

Three places, so that the claim of this section is not overstated.

- The Legendre cell's T-matrix at every power of the frequency was derived in exact arithmetic in Python
  (`scripts/derive_legendre_cell_dynamic.py`, October 2026). The Legendre paper cites no file of
  `Mathematica/`. The structure it exploits is the archive's.
- The stable evaluation of the touching integrals, by a banded relation among Legendre moments, is in
  Python (`cubic_scattering/graded_voxel/legendre_moments.py`, 4 October 2026). Its master integrals and
  its forty-digit reference are notebooks.
- In March 2026 the first Python module for the cube's T-matrix was committed three days before its
  notebook twin. Both rest on the archive's derivations.

## 7. The contributions, calibrated against prior art

The question is what is the author's own. Each row says what the contribution is, when it was made and
how it stands against what this review found in the literature. 'Found' means found by this review: a
search is not a proof of absence.

### 7.1 The thesis (1996)

| Contribution | Standing | Basis |
| --- | --- | --- |
| An exactly solved layered reference with the lateral coupling carried by lattice propagators and FFT | The strongest idea of the thesis, and early for elastic waves. Relatives appeared later: integral equations with FFT in a layered host for acoustic waves (Malovichko and co-authors, 2017 and 2018) | paper; search |
| The screen approximation read as one sweep of a splitting, and used as a preconditioner: 18 iterations against 38 without it at a contrast of 10% | The sweeping preconditioners of Engquist and Ying (2011) and their successors are the later, developed form of the same thought | paper; memory |
| The self term of an effective point scatterer in closed form | The seed of idea 3 | paper |
| Summation by a variational formula and by GMRES | Sound, but less new than the thesis took it to be: Krylov methods were already in use for scattering integral equations in other fields | paper; memory |
| Numerical evidence | Thin: the benchmark has 57,600 unknowns, in the 2½-D setting only. The 2026 edition of the thesis records two defects in the 1996 propagation program (a loop indexed with a stale variable, and free-surface coefficients used before they were set), both corrected in the port | paper |

### 7.2 The notebook years (2001 to 2019)

This is the part a reading of the repository alone misses. None of it was published, so none of it has
standing in the literature; what it shows is how long the author has held the ideas and how far they had
gone before 2026.

| Contribution | Dates | Standing | Basis |
| --- | --- | --- | --- |
| The scattering equations written out in three Cartesian dimensions | 2007 | The step from the thesis's 2½-D model towards a fully three-dimensional one | checked |
| The integrals of the elastic Green's tensor over a cube in closed form, on π, √3 and logarithms | 2011 | Integrals of this family are classical (box integrals, compared in 17.5.3; Eshelby's problem for a cuboid; the electromagnetic Green's tensor integrated over a cuboid). The elastic tensor and the complete set of moments are the author's working | checked; read; memory |
| A self-consistent cell: displacement, first gradients and second gradients at the centre, in one block system that splits by parity | 2011 to 2012 | The origin of the nine-component and 27-component cells of 2026, and of the Legendre paper's structure | checked |
| The closed-form inverse by symmetry | January 2013 | The origin of the Legendre paper's blocks of at most four | checked |
| The moments as a series in the frequency | 2011, 2015 | The origin of idea 5 | checked |
| Volume integrals taken to the faces | 2011, 2013 | The origin of the reductions used in the closed-form papers | checked |
| A scattering paper drafted in notebook form | 2016, 2019 | Not published | checked |

### 7.3 The repository (2026)

| Contribution | Standing | Basis |
| --- | --- | --- |
| **The two-term error law.** The error of the far field is the error of the first-order term plus the nonlinear fraction of the response times the relative projection error of the medium times a factor of order one, all available before the solve | The most original result of the programme. This review found nothing like it for volume integral equations | paper; search |
| Polynomial Galerkin cells for the elastic volume integral equation, with the rule that field and medium must be matched in degree | New for elastic waves as far as found. Higher-order bases for electromagnetic volume integral equations exist (the papers cite them) | paper; search |
| The coupling integrals at a welded interface: the static image in closed form, with the next term, of order ω² | The most original of the closed-form papers, and the one with the thinnest literature beside it. Its neighbours are the extraction of static images in layered-media electromagnetics, which the paper does not yet cite | paper; memory |
| The touching-cell integrals exact and stable to round-off, and the self block on six constants | The integrals are of a classical family. What is new is the elastic tensor, the stable evaluation in a Legendre basis and the use of the coefficients over a sweep of frequencies | paper; search |
| Negative results, each quantified: first order at a sharp surface at every degree; sweeps in three dimensions do not compress; an octree saves cells and not time; a tree of mixed degree gains only while it is small | Worth as much as the positive results, and rarely published | paper |

Two results are as known theory predicts and should be presented that way.

- **The constants.** For a uniform cell the first-order reflection of a Galerkin cell of half-width h is
  the partial sum, to degree p, of the series j₀(2kh) = Σ (2l+1)(−1)^l j_l(kh)². Its relative error is
  the first omitted term, (−1)^p (2p+3) j_{p+1}(kh)² / j₀(2kh), which is (−1)^p c_p (kd)^(2p+2) with
  c_p = [(p+1)!]² / [(2p+2)! (2p+3)!]: 1/12, 1/720 and 1/100800 (basis: checked, re-derived here).
- **The gain over point matching.** Given the same cell mean of the medium, the Galerkin cell of degree
  one needs 7.5 to 25 times fewer unknowns; at equal degree the point cell is the more accurate by 1.6 to
  1.9 times on a sphere. The gain is cheap order, not accuracy cell for cell, and the Error paper now
  says so (basis: paper).

Two results are not the author's, and the papers should keep saying so.

- **Order 2p+2 itself** is proved for the scalar equation by Bannister, Hewett and Gibbs (2026), whom the
  Error paper cites.
- **The impedance march** with its lateral treatment in the Fourier domain is the construction of
  Haines, Hulme and Yu (2004), as the report concedes. The treatment of a sphere's cross-section through
  its area, which keeps fourth order on a sharp sphere, appears to be original.

### 7.4 In one paragraph

The author's own line is continuous: an exactly solved layered reference (1996); a cell whose
interaction with itself is done in closed form, from a point (1996) to a cube in three dimensions (2011
to 2016) to a Galerkin cell at every power of the frequency (2026); and, new in 2026, an error law that
says before the solve what a given cell can deliver. The first two were worked out in notebooks long
before the repository existed. The third is the result most likely to matter to others.

## 8. The evidence

### 8.1 What this review checked itself

| Check | Result | Record |
| --- | --- | --- |
| The checkout against the remote, 24 December 2026 | Up to date | None |
| The constants of the error law, re-derived analytically (Section 7.3) | 1/12, 1/720, 1/100800 with sign (−1)^p; and the point-matching constants, since sinc(kh)/sinc(2kh) − 1 = (kd)²/8 + ... and sinc(kh) − 1 = −(kd)²/24 + ... | This note |
| The error law in an independent one-dimensional scalar scheme, written from scratch | Constants and orders reproduced (Section 8.2) | `scripts/crosscheck_error_law_1d.json` |
| The stored registry of orders (260 error sequences), read for the layer | Fitted orders 2.0000, 4.0000, 6.0003 and 8.0003 for cells of degree 0 to 3; 4.0001 for degree one in a stratified background; 4.0010 for P and 3.9991 for SV at oblique incidence | `scripts/compute_convergence_orders.json` |
| Stored figures against the papers' text (the sharp-sphere table, the unknown counts 7.5 and 17.6, the contrast sweep, the slab's point-matching law) | All matched | The records beside the measuring scripts |
| A constant cell cut by a jump in the modulus, in one dimension | The loss of order is the arithmetic mean of the modulus; the harmonic mean restores second order (Section 8.3) | `scripts/measure_cut_cell_1d.json` |
| The dates of the notebooks | 205 notebooks surveyed, 118 with cell times (Sections 3.2 and 16) | `scripts/survey_notebook_dates.json` |
| First-commit dates of the 290 tracked files of `Mathematica/` | Section 3.3 | The history of the repository |
| The openings of eleven archive notebooks | Section 6.4 | This note |
| Which papers cite which neighbouring literatures | Section 11 | This note |

### 8.2 The independent check of the error law

**The experiment.** A scalar wave in one dimension, u'' + k²(1 + ε(x))u = 0, with ε non-zero on a slab of
thickness D and a plane wave incident from the left. The integral equation is solved on N equal cells,
the field held in Legendre polynomials of degree p in each cell and the medium projected onto degree r,
with Galerkin testing. The reference is the closed-form slab where ε is uniform and a direct integration
of the differential equation where it varies; the two references agree to 3.2e-15. Here k = 3 and D = 1,
so the wavenumber times the cell size is kd = 3/N. The scheme shares no code with the package or with
the notebooks.

**The constants.** At a weak contrast (ε = 1e-5) the relative error of the reflection coefficient is
divided by (kd)^(2p+2). Each row should approach the closed-form constant as the cells shrink, and does.

| Degree p | Predicted constant | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 8.3333e-2 | 1.0762e-1 | 8.8313e-2 | 8.4531e-2 | 8.3637e-2 | 8.3416e-2 |
| 1 | −1.3889e-3 | −1.8953e-3 | −1.4916e-3 | −1.4133e-3 | −1.3948e-3 | not run |
| 2 | 9.9206e-6 | 1.3888e-5 | 1.0724e-5 | 1.0115e-5 | not run | not run |

The finest values differ from the constants by 0.10%, 0.43% and 2.0%, and the sign alternates as
predicted.

**The orders at a contrast of 50%.** The apparent order between successive halvings of the cell, for a
uniform slab.

| Degree p | Law | Orders, N = 2 to 32 | Error at N = 32 |
| --- | --- | --- | --- |
| 0 | 2 | 1.73, 1.92, 1.98, 2.00 | 6.99e-4 |
| 1 | 4 | 4.18, 4.03, 4.01, 4.00 | 4.73e-7 |
| 2 | 6 | 6.25, 5.93, 5.98, 5.99 | 1.45e-11 |

**The matching rule.** A medium that varies smoothly inside every cell, for seven pairs of field degree
p and medium degree r. The order should be the smaller of 2p+2 and 2r+2: raising one degree alone gains
nothing.

| p | r | Law | Order at the finest pair of grids |
| --- | --- | --- | --- |
| 0 | 0 | 2 | 2.00 |
| 1 | 0 | 2 | 2.00 |
| 0 | 1 | 2 | 2.00 |
| 1 | 1 | 4 | 4.00 |
| 2 | 1 | 4 | 4.00 |
| 1 | 2 | 4 | 4.01 |
| 2 | 2 | 6 | 6.00 |

**What it shows and what it does not.** The law holds in a scheme that shares nothing with the author's
code, so it is a property of the method and not of an implementation. It is a scalar analogue in one
dimension: it says nothing about elastic waves, about three dimensions or about the second term of the
law.

### 8.3 The cut-cell experiment

**The question.** On a sharp surface the voxel scheme is of first order at every degree. Is that a
property of the problem, or of the medium that a cell cut by the surface is given?

**The experiment.** One dimension, (M u')' + ρω²u = 0, with a slab of modulus M₁ and density ρ₁ in a
background of unit modulus and density. Each cell holds one displacement and one independent strain,
both constant, with Galerkin testing. The cells are equal and the slab's faces, at 1/3 and 2/3, fall
inside cells; the grids N = 4, 16, 64, 256 and 1,024 cut their cells in the same proportions, so the
order between grids is clean. A cut cell is given either the *arithmetic* mean of the modulus by volume,
which is what projecting the medium onto constants gives, or the *harmonic* mean, which is the laminate
(Backus) average for a normal along the axis. The density is the arithmetic mean in both. The reference
is the exact slab, and k = 3.

The table gives the relative error of the reflection coefficient on the coarsest and finest grids and the
apparent order over the last three intervals.

| Case | Cut cell | Error, N = 4 | Error, N = 1,024 | Orders |
| --- | --- | --- | --- | --- |
| Control: faces on cell faces, M₁ = 1.5, ρ₁ = 1.2 | either (identical) | 4.52e-2 | 6.57e-7 | 2.00, 2.00, 2.00 |
| Faces inside cells, M₁ = 1.5, ρ₁ = 1.2 | arithmetic | 7.89e-2 | 2.27e-4 | 0.62, 0.92, 0.98 |
| | harmonic | 1.51e-1 | 2.68e-6 | 1.98, 2.00, 2.00 |
| Modulus only, M₁ = 1.5 | arithmetic | 2.82e-2 | 3.75e-4 | 0.78, 0.95, 0.99 |
| | harmonic | 1.39e-1 | 2.44e-6 | 1.98, 2.00, 2.00 |
| Density only, ρ₁ = 1.2 | either (identical) | 1.87e-1 | 3.43e-6 | 1.98, 2.00, 2.00 |
| Fourfold modulus, M₁ = 4 | arithmetic | 2.85e-1 | 1.20e-3 | 0.99, 1.00, 1.00 |
| | harmonic | 9.38e-2 | 1.51e-6 | 1.99, 2.00, 2.00 |

A sixth case, with other cut fractions (N = 8, 32, 128 and 512), gives 0.79 and 0.95 for the arithmetic
mean and 2.01 and 2.00 for the harmonic.

**What it shows.** A jump in the density loses nothing. A jump in the modulus loses a whole order when
the cut cell holds the arithmetic mean and loses nothing when it holds the harmonic mean, at a contrast
of 1.5 and of 4 alike. At N = 1,024 the harmonic mean is 85 to 800 times the more accurate.

**Why.** Across a welded surface the traction is continuous and the normal strain jumps. A cell that
holds one strain and one modulus can reproduce the mean traction only if its modulus is the harmonic
mean: the compliances add, not the stiffnesses.

**What it does not show.** One dimension has only the normal direction. On a curved surface in three
dimensions the laminate average is anisotropic (transversely isotropic about the local normal), and
it does not restore second order there: Section 10.2 gives the measurement, and what does.

### 8.4 Evidence relied on without rerunning

| Fact | Source | Basis |
| --- | --- | --- |
| The largest solves are whole-space spheres: 463,400 cells and 4,170,600 unknowns at k_S a = 1, solved in 50.2 s on a GPU in double precision (0.318 s a product, four iterations to about 2e-10), 37.3 s in single precision and 283 s on CPUs | `scripts/data/fft_sphere_scaling_*.jsonl` | record |
| The record of the stratified-background solver stops at 5,184 cells (36 across, four planes): 895 s to set up, 183 s to build the operator and 138 s for one product | `scripts/data/interface_matrix_free_scaling.jsonl`, 16 October 2026 | record |
| Doubling the number of planes from 4 to 8 multiplies the time of one product by 3.6 (12 cells across: 67.0 s to 243 s) and by 3.95 (24 across: 95.2 s to 376 s) | The same file | record |
| The sharp sphere is of first order, confirmed on grids to 1.33 million unknowns | Error paper, abstract | paper |
| A full sweep in three dimensions does not scale: 68 GB of accumulators and a 615 GB stack at 16 cells cubed; it was replaced by real-space tables with a transformed reverberation, 36 times cheaper | Report `DirectionalSweepSolver` | paper |
| The Coupling paper's gains over quadrature, 2.3 to 5.2 times over 256 frequencies and 7.9 to 16.5 times over 1,024, leave out the universal table (3,802 s, computed once for every model) and the solve at each frequency. *Withdrawn on 29 December: see the table of claims in Section 17* | Coupling paper | paper |
| Five entries of withdrawn or corrected results, among them three defects of the slab solver corrected on 11 November 2026 and a Mie arbiter with three sign errors before 20 September 2026 | `LatexPDFs/README.md` | checked (read) |
| A wrong sign of SciPy's spherical Bessel function at a negative zero made one gate fail from the day it was written; it went unseen because the gate was not rerun | `cubic_scattering/special.py` | checked (read) |

### 8.5 What was not run

The test suite, the gate scripts and the repository's notebooks were not run, and no paper was rebuilt.
The linter and the type checker were run only on the three scripts this review added.

## 9. What is not established

- **The law is measured and derived, not proved.** Its constants are closed forms and its orders are
  measured to four figures, but there is no theorem beyond the first-order term.
- **No comparison with an independent code.** Every arbiter is an exact solution: a layer, a sphere, a
  graded sphere. No result has been compared with another method on a model that has no exact solution,
  and that is the kind of model the programme exists for.
- **The stratified background has been run only small.** 5,184 cells, with the time of a product nearly
  quadrupling when the planes double.
- **Sharp surfaces are of first order.** Constant cells hold the surface; cells of degree one or two do
  not, because the fitted medium overshoots into values no material has.
- **The gates keep no verdict.** There are 102 gate scripts. One writes its data to a file and one writes
  a specification; the other hundred print and exit. Nothing runs them automatically, and one failed
  unseen from the day it was written.
- **Nothing has appeared in print,** as far as the repository shows. The four papers are in preparation
  and the archive is unpublished.
- **The surface waves of the thesis's last chapter** were never finished, and the 2026 work has not
  taken them up.
- **Gradients for inversion** exist only in the 2½-D setting (report `AdjointStateGradients`).
- **The archive was outlined, not read.** The provenance of Section 6 rests on dates, headings, the
  names of symbols and the openings of eleven notebooks.

## 10. Three directions

Each direction is given with why it matters, what must be true for it to work, what has been tested, a
first step and what would count as success. None is a recommendation to cut anything.

### 10.1 Run the thesis's own problem in three dimensions, against an independent code

**Corrected on 29 December 2026.** The first premise below already holds, and the reading of the record in Section 8.4
was wrong. The recursion that accumulates the coupling across planes in two passes was built in October
(`stratified_apply.WholeSpaceMarch`), and a box of 32 planes had been solved with it. The jump from 4 to 8 planes is the
start of that recursion, which acts only between planes three or more apart, and not the growth. One product, 12 cells
across, measured again:

| Planes | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- |
| Seconds | 9.4 | 22.9 | 30.8 | 45.2 |

From 8 to 32 planes the time doubles while the planes quadruple
(`scripts/measure_interface_matrix_free_scaling.py --planes`). What remains of this direction is the comparison: no
independent three-dimensional code is installed, and no model has been built for one. The text below is as first written.

**Why.** The programme was built for a heterogeneous region in a layered Earth. Its exact arbiters are
whole-space bodies, and its largest solves are whole-space spheres. The stratified solver, which is the
point of the thesis, has a record that stops at 5,184 cells. Until a layered model is solved at a
realistic size and compared with another method, the series is strong in theory and untested in the
setting it was made for. It would also be the first use of the frequency-independent coefficients at
the scale they were designed for: a sweep over a band of frequencies, turned into seismograms.

**What must be true.**

1. The product with the stratified operator must grow about linearly with the number of planes. It grows
   nearly quadratically now (Section 8.4). The plane-wave form of the reference suggests a recursion that
   accumulates the coupling across planes in two passes, which is the thesis's own Riccati idea. Whether
   that keeps the accuracy of the stored kernels next to an interface, where the Interface paper's closed
   forms are needed, is unverified. The earlier finding that sweeps do not scale concerned a sweep in all
   three directions and does not settle this.
2. An independent code must be able to run the same model. A spectral-element code is the natural
   choice. This was not tried.

**First step.** Time one product at 4, 8, 16 and 32 planes at a fixed lateral size, and store the
timings beside the script. This costs minutes and says whether the first premise holds before anything
is built.

**Then.** A block of lateral heterogeneity in a gradient zone, at about the size of the thesis's
benchmark carried to three dimensions, over a band of frequencies, against the independent code.

**What would count as success.** The exponent of the product's time against the number of planes falls
from about 1.9 to near 1; and the two codes agree to within the error that the two-term law predicts
before the solve. The second is the stronger test, because the law would then have been tested where no
exact solution exists.

**Risks.** The recursion may lose accuracy at interfaces. Building an independent comparison is real
work. A time-domain code must be compared through a Fourier transform, with its own error.

**Can it be done? A study of 31 December 2026.** Yes, and the outside code is the cheap part. Nothing was installed or run; the sizes, times and prices are in
`scripts/estimate_layered_comparison.py` and its `.json`.

*Which code.* SPECFEM3D Cartesian, in its development version.

| Code | For | Against |
| --- | --- | --- |
| [SPECFEM3D](https://github.com/SPECFEM/specfem3d) (GPL 3) | Its elements can end at the interface. It sends a plane wave into a layered model, which is the only incident wave our layered solver takes. Runs on ARM processors and on GPUs | The last release, 4.1.1 of March 2024, is not enough: the plane-wave part was reworked for GPUs later, and its S wave was corrected on 6 October 2026 |
| [SW4](https://github.com/geodynamics/sw4) (GPL) | Fourth order in space and time, GPUs | Finite differences on a grid. We found no plane wave from below in its guide, so our solver would need a point source first |
| [Devito](https://github.com/devitocodes/devito) (MIT) | Generates its own finite-difference code | The comparison code would be ours to write, hence less independent |

No open three-dimensional elastic code that works at one frequency was found, in a search that was not a survey.

*The model.* Two half-spaces, 5.0, 3.0 km/s and 2.5 g/cm3 above 6.5, 3.6 and 2.8, with a smooth body of 2.4 by 2.4 by 1.6 km across the interface: 24 x 24 x 16 cells. One SPECFEM3D run gives three frequencies, at which the body is 1.3, 2.5
and 3.8 S wavelengths across. SPECFEM3D's plane wave comes from below, so the model is turned upside down for it. Its free surface goes to the far side of the mesh and is kept out by the time window: our solver has none.

*What each side costs.*

| | Size | Time | Price |
| --- | --- | --- | --- |
| SPECFEM3D, boundary 13 km away, so that nothing it reflects arrives in the 4 s compared | 750,000 elements, 2,300 steps, 7 GB in single precision, 15 GB in double | about half an hour on 8 Graviton cores, good to a factor of a few | about US$0.30 |
| The same, boundary 3 km away and trusted to absorb | 20,000 elements | under a minute | under a cent |
| Our solver, one frequency, one wave | 9,216 cells, 4 GB | on the Mac 6 to 11 minutes to set up once, then 15 to 18 minutes (56 s a product, measured; 16 to 19 products, from smaller boxes) | none |

SPECFEM3D's speed is taken from one published run on another ARM processor, in single precision. The products per solve were counted on boxes of at most 32 layers and 24 cells across, not on this one.

*Where to run.* **Graviton first** (r7g.2xlarge, 8 cores, 64 GB, US$0.51 an hour in Sydney). Our image already exists for it, both solvers run there, and SPECFEM3D can use double precision and its better absorbing layer. **An L4** (g6.2xlarge, US$1.27 an hour) suits SPECFEM3D alone
and only in single precision: its source says double is not supported on GPUs, and its absorbing layer is [reported not to work there](https://arxiv.org/html/2609.03644). Our layered solver has no GPU version. The L4 becomes worth its price for a much larger model. The whole comparison,
with checks and a finer mesh, should stay below US$20.

*What must be added to our solver* (both done on 31 December 2026, see below).

1. A contrast that varies within the cell. `cell_contrasts` takes one value for each cell, which gives second order only in a graded body.
2. Receivers away from the body. The solver returns fields in its cells, and a cell without contrast serves as a receiver; this has not been tried for a plane of them outside the body.

*Order of work*, each step a condition for the next:

1. SPECFEM3D on the two half-spaces without a body, P and S, against the exact plane waves. This tests the plane wave and its recent correction.
2. SPECFEM3D on the graded sphere in a uniform medium, against the exact series. This measures its own error, without which a difference between the two codes says nothing.
3. The two additions to our solver, each tested by itself.
4. The body at the interface, on two grids of ours and two meshes of theirs. Success is a difference no larger than the two measured errors together.

*Risks.* The scattered field is the difference of two SPECFEM3D runs, with and without the body, so that single precision costs digits. SPECFEM3D treats a wave at exactly vertical incidence as one very slightly inclined; an inclined wave avoids the question. The development version must be
pinned to one commit.

The comparison code goes on a branch of its own; this review and the solver stay on `main`.

**Steps 1 and 2 are done, 31 December 2026: SPECFEM3D agrees with the exact solutions.** Branch `specfem-comparison`, folder `comparison/specfem`, results in
`check_exact.json` there. Relative errors at the three frequencies (1.59, 3.18 and 4.77 Hz):

| Case | Element, time step | 1.59 Hz | 3.18 Hz | 4.77 Hz |
| --- | --- | --- | --- | --- |
| Two half-spaces, P | 333 m, extrapolated to step zero | 2.1e-06 | 4.8e-05 | 7.6e-04 |
| Two half-spaces, SV | 333 m, extrapolated to step zero | 1.0e-05 | 3.0e-04 | 2.8e-03 |
| Graded sphere, scattered field, boundary at 6 km | 250 m, extrapolated to step zero | 2.9e-03 | 1.7e-03 | 2.2e-03 |
| Graded sphere, scattered field, boundary at 8 km | 250 m, 0.002 s | 3.9e-04 | 2.8e-03 | 9.2e-03 |

- *What limits it.* The time step at the higher frequencies, with an error of second order that extrapolation removes; at the lowest frequency, waves
  sent back by the absorbing boundary. Moving the boundary from 6 to 8 km took that error from 0.30 % to 0.04 %. The two remedies have not yet been used together.
- *What this means for step 4.* The outside code can be trusted to about 0.3 % at all three frequencies now, and probably better with the larger box and two time steps.
- *Four changes were needed* in the version used: a free surface on top of every layered model, the period of the Fourier transform, a variable that is not
  set for an S wave, and a tolerance too small for a mesh of cubes. The patches and two traps are described in the folder's README.
- *Cost.* 22 runs in 57 minutes on 8 Graviton cores, about US$0.65 for the machine including its idle time.

**Step 3 is done, 31 December 2026: the layered solver has both additions.**

- *A contrast that varies within the cell.* `GradedBody` in `cubic_scattering/interface_solver.py`: a profile times one contrast on each side of the interface.
- *Receivers outside the body.* `scattered_field` in `cubic_scattering/interface_receivers.py`: displacement and strain at any point on either side, at least one half-width of a cell from the body.
  It agrees with the solver's own receiver cells to 1e-6, and displacement and traction are continuous across the interface to 1e-7.
- *Convergence.* An ellipsoid with a graded shell across the interface, contrast 0.3, five receivers outside (`scripts/measure_interface_graded_body.py`, results beside it):

| Field, contrast in a cell | Error with 4, 6, 8, 12 cells across | Order from the differences between three grids |
| --- | --- | --- |
| constant, constant | 2.3e-02, 9.6e-03, 5.3e-03, not run | 2.30 |
| linear, constant | 3.0e-02, 1.2e-02, 6.8e-03, not run | 2.26 |
| linear, linear | 2.9e-03, 5.8e-04, 2.0e-04, 3.9e-05 | 4.04 (4, 6, 8), 3.61 (6, 8, 12) |

The expected orders are 2, 2 and 4. The errors are taken against the linear cells extrapolated from 8 and 12 across; the orders need no reference. The dip to 3.61 belongs to the body and not to the interface: a graded sphere
in a uniform medium, solved by the whole-space solver and compared with its exact field, gives 4.13 and 3.52 on the same grids, then 3.72 and 3.86 on finer ones (`scripts/measure_graded_body_control.py`).
So on these grids the interface is no less accurate than the uniform medium; the approach to 4 on finer grids was seen only there.

**Step 4 is done, 31 December 2026: the two codes agree on a body across the interface, where no exact solution exists.**
Branch `specfem-comparison`, folder `comparison/specfem`, results in `compare_body.json` there. The body has half-axes of 1.2, 1.2 and 0.8 km and adds 8 GPa to both elastic moduli and 0.3 g/cm3 to the density
in its core (S speed up by 10 % on one side of the interface and 5 % on the other). An inclined P wave is scattered to eight receivers outside the body, on both sides. Relative to the scattered field:

| | 1.59 Hz | 3.18 Hz | 4.77 Hz |
| --- | --- | --- | --- |
| Error of SPECFEM3D: mesh and boundary together, upper estimates | 0.05 % | 0.20 % | 0.68 % |
| Error of ours, 24 x 24 x 16 cells of degree one | 0.006 % | 0.04 % | 0.08 % |
| **Difference between the two codes** | **0.03 %** | **0.05 %** | **0.10 %** |

- *The test set beforehand* was a difference no larger than the measured errors together. It is met at all three frequencies, with room to spare.
- *Our error converges as predicted.* Grids of 12, 18 and 24 cells across give orders of 4.1, 4.2 and 4.7 from their differences, where four is expected.
- *What it does not show.* One body, one incident P wave, one contrast, and frequencies up to 3.8 S wavelengths across the body. The surface of the body is smooth; a sharp one was not tried.
- *The interface matters in this test.* With the reflected and transmitted coupling between cells left out, our field changes by 9, 26 and 27 % at the three frequencies, 280 to 500 times the difference between the codes
  (`measure_interface_share.json`, same folder).
- *In the Interface paper* since 31 December 2026, as its Section 8 with a drawing of the scattering geometry.
- *Cost.* Eight SPECFEM3D runs in 90 minutes on 8 Graviton cores, about US$0.85; our nine solutions about 40 minutes on the Mac.

### 10.2 Cells cut by a surface: averages fail to restore the order, cells that end at the surface do it

**Result, 29 December 2026.** The order $2p+2$ of a smooth medium is restored at a sharp surface on the regular grid, for
constant and for linear fields, with no averaged medium and as many unknowns as whole cells have. In a volume integral equation the source
lies inside the body only, so a cut cell keeps the body's own medium and its field, constant or linear, applies to its part inside the
body (`graded_voxel/cut_element.py`). The product stays an FFT over the whole grid, each part acting through its first moments,
plus stored corrections with exact shapes for pairs a few cells apart. Total error relative to the peak of the exact far field
(`scripts/measure_cut_cell_sphere.py`, `scripts/measure_cut_element_sphere.py`), first with constant fields at 64 cells across:

| $k_S a$ | Contrast | Plain mean | Laminate | Oblique average | Ends at the surface | Its order, 16 to 64 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | x 1 | 2.52e-04 | 3.01e-05 | 3.28e-05 | 8.51e-06 | 2.00 |
| 0.5 | x 8 | 1.59e-03 | 1.64e-04 | 7.50e-05 | 6.95e-06 | 2.10 |
| 2 | x 1 | 7.29e-04 | 5.69e-04 | 4.97e-04 | 9.40e-05 | 2.03 |
| 2 | x 8 | 3.36e-03 | 8.98e-04 | 4.71e-04 | 9.01e-05 | 2.04 |

and with linear fields, which take four times the unknowns:

| $k_S a$ | Contrast | 4 across | 8 across | 16 across | Orders |
| --- | --- | --- | --- | --- | --- |
| 0.5 | x 1 | 8.29e-07 | 4.75e-08 | 3.52e-08 | 4.13, then the floor |
| 0.5 | x 8 | 8.05e-07 | 1.40e-07 | 1.80e-07 | the floor from 8 across |
| 2 | x 1 | 2.35e-04 | 1.39e-05 | 8.50e-07 | 4.07, 4.04 |
| 2 | x 8 | 2.29e-04 | 1.43e-05 | 1.08e-06 | 4.00, 3.74 |

On 8 cells across that is 440 to 11,000 times smaller than with constant fields.

**The floor.** The coupling is approximate in two ways: pairs beyond the reach act through moments only, and the shapes of nearer
ones are held by sub-cells. At a fixed reach and number of sub-cells the error of both falls at about first order in the cell size,
so the order $2p+2$ holds down to a floor, and is kept only if both grow as the grid is refined. At $k_S a = 0.5$ and eight times
the contrast, on 8 cells across, the error is 4.1e-07, 1.4e-07 and 8.6e-08 for a reach of 2, 3 and 4 cells. Constant fields do not see the
floor on these grids. An earlier statement here, that second order is restored, did not say this.

**A defect found on the way.** The surface term first took one normal for a whole cell. On coarse grids the surface turns
across a cell, and the static strain of a sphere 4 cells across was wrong by 4.5e-04 against Eshelby's exact value however the pairs
were integrated; with the normal of each sub-cell it is 9e-06. The error with linear fields on that grid fell 24-fold.

**What is new and what is not.** The idea was suggested by the enriched elements of Gehrig and Schneider (2026,
arXiv 2601.02172), whose method solves for the displacement in both media and so needs extra unknowns. For the scalar
equation Bannister, Hewett and Gibbs (2026, arXiv 2602.05005) prove second order for the far field with constant elements on a
mesh that ends exactly at the boundary, which the parts of the cells are, and their Theorem 3.8 gives fourth for linear ones (but less than $2p+2$ from degree two on); they note that a regular grid would allow a fast product and that the
integrals over cut elements are then hard, and build no such solver. High-order solvers on fitted triangles exist for the
scalar equation in two dimensions (Anderson and co-authors, 2026, arXiv 2608.17615). What was not found, in web searches of 29 December and not a
systematic survey, is a fast product on a regular grid with cells that end at the surface, for elastic waves in three
dimensions. The principle is therefore not to be claimed as new; the elastic scheme, its fast product and its self term may be, with
'we know of no'.

**Cost.** Constant fields use a reach of 2 and 4 x 4 x 4 sub-cells: about two and a half minutes at 64 across on the Mac, with 1.5 GB of
stored corrections in single precision. Linear fields use a reach of 3 and 8 x 8 x 8 sub-cells: at 16 across the stored
corrections take 2.3 minutes and 3.3 GB, and a solution 25 s. Memory is what stops linear fields at 16 across here. The solutions take 6
to 11 products.

**Checked three ways.** The static mean strain of a sphere under a uniform stress source agrees with Eshelby's to 1.5e-04 on 8 cells across
(`scripts/check_cut_element_static.py`). The equations for constant fields were solved again with every pair summed over one fine grid
(`scripts/check_cut_element_by_fine_grid.py`): at $k_S a = 0.5$ and eight times the contrast the two far fields differ by 3.2e-05 of the peak
at 4 cells across and 8.1e-06 at 8, where the error itself is 5.0e-04. Single blocks agree with direct sums over their sub-cells.

**Tried on one uniform sphere only.** A body with edges, where the field itself is singular, a softer body, other shapes and a body that
varies inside are open. The code takes its shapes from `sphere_elements`; another body needs the moments of its parts and its normals.

**The averages.** The rest of this section is the route by which the above was reached.

The laminate, measured first: the order stays at one and the error falls about tenfold. The solver takes any 9 x 9
contrast in a cell, so nothing but the medium of the cut cells was changed (`graded_voxel/cut_cell.py`). The table gives
the error at 64 cells across less its first-order part, which no rule can change, as a fraction of the peak of the exact
far field (`scripts/measure_cut_cell_sphere.py`; the arithmetic rows repeat the stored errors to 12 digits).
'Directional' is the laminate's correction averaged over all directions of the normal.

| $k_S a$ | Contrast | Arithmetic | Laminate | Directional | Order of the laminate, 32 to 64 |
| --- | --- | --- | --- | --- | --- |
| 0.5 | x 1 | 2.54e-4 | 2.56e-5 | 3.17e-5 | 1.02 |
| 0.5 | x 8 | 1.59e-3 | 1.65e-4 | 3.72e-4 | 1.03 |
| 2 | x 1 | 5.25e-4 | 7.44e-5 | 2.61e-4 | 1.03 |
| 2 | x 8 | 3.41e-3 | 4.47e-4 | 1.65e-3 | 1.06 |

At $k_S a = 2$ the laminate looked like second order as far as 16 across (1.8 to 1.9) and was not. The laminate is
exact for a surface parallel to the faces of the cells; the residue a slanted surface leaves in the cells has Fourier
components in other directions than the normal. The *oblique* average weights the laminate's operator over those directions so that the
scheme's term of second order in the contrast is exact as the cell shrinks. The same error at 64 across falls to
8.09e-07, 4.53e-05, 2.31e-05 and 1.76e-04 in the four rows, but at $k_S a = 0.5$ its order there is again
0.94 and 0.75. Hirono, Yoshikuni and Yamanaka (2010, Applied Optics 49, 1080) had made cell properties depend on
the angle between surface and grid, for light in two dimensions at two slopes. The text below is as first written.

**Why.** First order at a sharp surface is the largest limitation the Error paper reports, and geology
is full of sharp surfaces. The paper says that a constant cell holds the fraction of its volume inside
the body, which is the arithmetic mean. For cut cells of degree one or two it notes a remedy that was
not tried, a fit kept within the range of the two media. Neither is the laminate average.

**What must be true.** That the loss of order comes from the medium given to the cut cells and not from
the representation of the field. In one dimension this is now shown (Section 8.3). In three dimensions
the laminate average of two isotropic media is transversely isotropic about the local normal: harmonic
for the stiffness along the normal, arithmetic along the surface, with the density arithmetic. So a cut
cell must carry an anisotropic contrast. Whether the cell blocks accept a general contrast was not
checked.

**What is known elsewhere.** The idea is established in neighbouring methods: for finite differences in
seismology (Moczo and co-authors, 2002; Muir and co-authors, 1992, on the calculus of Schoenberg and
Muir, 1989), for electromagnetic grids, where an anisotropic average restores second order (Kottke,
Farjadpour and Johnson, 2008), and for FFT homogenisation as 'composite voxels' (Kabel, Merkert and
Schneider, 2015). The Error paper cites none of these. A caution from that last literature: a later
preprint, located by search and not read, reports that composite voxels improve the accuracy while
leaving the rate unchanged. The same could happen here. (Added on 27 December: the source of that statement,
Lendvai and Schneider (2024), has now been read and bears it out; see step 7 of 17.7.)

**First step.** A layer of cubes whose faces lie inside the cells. The physics is that of Section 8.3
and the code is the three-dimensional one, so the table of Section 8.3 should be reproduced. Then the
sharp sphere with constant cells against the exact Mie solution, on the grids already stored.

**What would count as success.** The order on the sharp sphere rises from 1 towards 2, and the second
term of the law, with the projection error redefined for the laminate medium, still predicts the error.
An improvement in the constant without a change of order would still be worth reporting, as a measured
answer to the question the paper leaves open.

**Risks.** A curved surface cuts cells obliquely and at corners, where no single normal exists. For
cells of degree one and above the obstacle is the overshoot of the fit, a different problem, and a
scheme with cells of high degree inside and constant laminate cells at the surface is untested.

### 10.3 Prove the law for the layer, and cite the neighbours

**Result, 30 December 2026.** The order $2\min(p,r)+2$ follows from an exact identity in a few lines, in three dimensions and for
elastic waves as well as for the layer, given a smooth medium. For the layer the leading error follows in closed
form at any strength of contrast, where the Error paper has it at first order only. Both were tested on an elastic layer with a profile
that varies, against an integration of the wave equation (`scripts/check_error_identity.py`). The Error paper has it as Appendix E. The size of the
error in three dimensions was derived from the same identity later that day, for constant and linear cells (below), and is in the same appendix.

*The identity.* Write the equation as $u=b+Kfu$ and the measured response as $R=\langle a,fu\rangle$, with $f$ the contrast, $K$ the
background's operator, $a$ the incident field of the reciprocal experiment and $\langle\,,\rangle$ without a conjugate. The scheme
holds the medium $f_h=\Pi_rf$ and the field $\Pi_pu$, and keeps their product whole. It therefore solves the same equation with $f$ replaced by
$F=f_h\Pi_p$, and its response is $R_h=\langle a,F(1-KF)^{-1}b\rangle$. From $f(1-Kf)^{-1}=(1-fK)^{-1}f$, and the same for $F$,

$$R_h-R=\langle v_h,(F-f)u\rangle,\qquad v_h=a+K^TF^Tv_h .$$

Nothing is neglected: $u$ is the exact field and $v_h$ the scheme's own adjoint field. With $v=a+K^Tfv$ the exact adjoint field,

$$R_h-R=\langle f_h-f,\,uv\rangle-\langle(1-\Pi_p)(f_hv),\,(1-\Pi_p)u\rangle+\langle(F^T-f)v,\,K(1-FK)^{-1}(F-f)u\rangle .$$

*The orders.* In the first term $f_h-f$ is orthogonal to the polynomials of degree $r$ in each cell, so $uv$ may be replaced by its own
projection error: order $2r+2$. The second is a product of two projection errors of degree $p$: order $2p+2$. In the third, $(F-f)u$ and
$(F^T-f)v$ are each of order $\min(p,r)+1$ in $L^2$, and $K(1-FK)^{-1}$ is bounded: order $2\min(p,r)+2$. The sum is of order $2\min(p,r)+2$,
which is the matching rule.

*What it assumes.* (1) $f$, $u$ and $v$ have $\max(p,r)+1$ derivatives inside every cell. A surface that cuts cells breaks this: $f_h-f$ is
then of order one on a share of the volume proportional to $d$, and the order is one, as measured. (2) $K$ is bounded on $L^2$. This holds for
the elastic operator with its strain rows, although its kernel is strongly singular. (3) $(1-FK)^{-1}$ is bounded as the cells
shrink. This was first left as an assumption for a strong elastic contrast, and is now proved. In the static limit $-K$ times the stiffness of
the background is an orthogonal projector in the energy product, so on the cells it is self-adjoint with its spectrum in $[0,1]$, and the inverse
is at most $1+\|s\|/c$, $s$ the relative contrast and $c\le1$ the least ratio of the total stiffness to the background's. The rest of $K$ is compact.
What remains to be assumed is a positive total stiffness and an equation with one solution. The bound was tested on the package's blocks,
2 to 4 cells across and at both degrees (`scripts/check_static_projector.py`).

*The leading term of the layer.* For $r=p$, with $q=p+1$, $\varphi$ the profile, $D_i$ the contrasts ($\omega^2\Delta\rho$ and $\Delta M$),
$u_i,v_i$ the displacement and the strain of the two exact fields, and $\varepsilon,\varepsilon_v$ the strains,

$$R_h-R\simeq-c_pd^{2p+2}\Bigl\{\sum_iD_i\!\int\!\bigl[\bigl((\varphi v_i)^{(q)}-\varphi^{(q)}v_i\bigr)u_i^{(q)}+\varphi^{(q)}(u_iv_i)^{(q)}\bigr]\mathrm dx
+\frac{\Delta M^2}{M_0}\!\int(\varphi\varepsilon_v)^{(q)}\bigl[\varphi^{(q)}\varepsilon+\varphi\varepsilon^{(q)}\bigr]\mathrm dx\Bigr\}.$$

The constants $c_p$ are those of the first-order error of a uniform layer. The last integral comes from the delta function in the kernel's
strain entry. In the long-wave limit at second order in the contrast the expression reduces to the relative projection error, the paper's law.

*The test.* Three contrasts, nine pairs $(p,r)$, 2 to 16 cells. The identity and its three parts equal the error of the scheme to
1e-14 of the response or better. Every order on the finest pair of grids is within 0.2 of the law. The error divided by the leading term, at 16 cells:

| Contrast (density, modulus) | p = r = 0 | p = r = 1 | p = r = 2 |
| --- | --- | --- | --- |
| weak (+0.01, +0.01) | 1.0134 + 0.0015i | 1.0001 - 0.0000i | 0.9990 + 0.0000i |
| strong, stiffer (+0.5, +2) | 1.0014 - 0.0000i | 1.0005 - 0.0003i | 0.9994 + 0.0000i |
| strong, softer (+0.5, -0.5) | 0.9893 - 0.0147i | 1.0029 + 0.0011i | 0.9957 - 0.0029i |

The departure from one falls by about four at each halving. On two cells and the soft layer the leading term is no guide at all.

*What it does not show.* It is the duality argument, which is standard (Pierce and Giles, 2000), applied to a scheme that also
replaces the medium. Five web searches on 30 December, not a survey, did not find the identity in this form; the nearest are Bannister, Hewett and
Gibbs (2026) for the order in the scalar equation and Brisard and Legoll (2014, arXiv 1411.0330) for stability with constant cells in static conduction. The proof gives the order in three dimensions and not
the constant. That the second term is the nonlinear fraction times the projection error times a factor of order one rests, as before, on the Error
paper's derivation at second order and on its measurements. The text below is as first written.

*The size of the error in three dimensions, 30 December 2026.* For cells with $p=r=0$ or 1 the leading part of the identity is a local integral over the
body. The first two parts are products of what the cells lose of smooth functions, whose mean squares are known. In the third, what is lost
repeats from cell to cell with no mean, and $K$ acts on it as the static operator $-\Gamma$. The result repeats too and keeps the parity of the
pattern, so for these two degrees it has no projection on the cells' polynomials: $FK$ annihilates it, the inverse $(1-FK)^{-1}$ acts as one,
and no cell problem is left to solve. With $\psi=(\mathbf u,\varepsilon)$ the exact field, $\psi^o$ the exact field for the wave sent in from the
observer, $\langle\psi^o,\psi\rangle=\omega^2\Delta\rho\,\mathbf u^o\cdot\mathbf u-\varepsilon^o:\Delta C:\varepsilon$, $\tau=\varphi\,\Delta C:\varepsilon$ and $h$ the
half-width of the cell, for constant cells

$$R_h-R\simeq\frac{h^2}{3}\sum_{j=1}^3\int\bigl[-\varphi\langle\partial_j\psi^o,\partial_j\psi\rangle-\partial_j\varphi\,\partial_j\langle\psi^o,\psi\rangle
+\partial_j\tau^o:\Gamma(\mathbf e_j):\partial_j\tau\bigr]\mathrm dV .$$

Linear cells have the same form with second derivatives, $h^4/45$ along each axis and $h^4/9$ for each pair, $\Gamma$ averaged over the plane's lattice.
It holds at any frequency and any contrast; the paper's factor $F$ is its part of second order in the contrast.

Tested on the graded sphere (core $a/2$, P wave in, P and SV out at three angles) with exact fields from the radial equations, which
give the exact far field to 6e-9. Nothing is fitted (`scripts/measure_error_from_fields.py`). The largest miss over the six amplitudes, relative
to the largest predicted error of its degree:

| $k_Sa$ | contrast | nonlinear fraction | constant cells, 32 across | linear cells, 24 across |
| --- | --- | --- | --- | --- |
| 2 | x 1 | 0.055 | 0.14% | 2.8% |
| 2 | x 8 | 0.39 | 0.9% | 4.1% |
| 2 | x 32 | 1.00 | 1.3% | 6.6% |
| 2 | x -7 (softer body) | 0.40 | 0.8% | 4.0% |
| 4 | x 8 | 0.32 | 1.1% | 4.1% |

Every miss falls about as the square of the cell. This accounts for the error at a large nonlinear fraction, which the Error paper had left open, and
is the first test of a softer body. Limits: a leading term, derived and not proved with a bound on what is left out; a smooth body only; equal degrees
of field and medium; not degree two, whose lost pattern is odd and can have a projection on the linear functions. The exact fields are
needed, so it does not predict the error before a solve. The two-term law does, roughly. A first attempt with fields solved on a grid of
degree-two cells failed for linear cells, because their second derivatives had not converged.

*Constant cells of fourth order, 30 December 2026.* The scheme's own fields are right to second order, and so are their differences between neighbouring cells.
On those the integral above is a sum over the faces between cells, and it can be taken out of the answer
(`scripts/measure_corrected_constant_cells.py`). It is linear in the observer's wave, so one further solve does it for all observers together (deferred).
It also needs no further solve: the same terms, which join each cell to its six neighbours, are added to the contrast before the solve (built in). On the
graded sphere, largest error over the six amplitudes at 32 cells across, with the order between 24 and 32 in brackets:

| $k_Sa$ | contrast | constant cells | deferred | built in | products, constant and built in |
| --- | --- | --- | --- | --- | --- |
| 2 | x 1 | 1.9e-3 (2.00) | 5.5e-6 (4.18) | 5.4e-6 (4.20) | 7, 7 |
| 2 | x 8 | 2.2e-3 (1.99) | 3.3e-5 (3.85) | 1.0e-5 (4.07) | 12, 12 |
| 2 | x 32 | 4.0e-3 (1.97) | 8.0e-5 (3.77) | 2.4e-5 (4.13) | 19, 25 |
| 2 | x -7 | 2.6e-3 (1.98) | 3.6e-5 (3.85) | 2.7e-6 (4.06) | 13, 13 |
| 4 | x 8 | 2.6e-3 (2.00) | 3.8e-5 (3.84) | 3.4e-5 (3.87) | 12, 13 |

Built in, the error at 32 across falls by 76 to 980. Against linear cells on 16 across (`measure_error_from_fields.py`), and at the same number of unknowns (constant
cells on 25.4 across, interpolated), its error is 2 to 23 times smaller; on the same grid, with a quarter of the unknowns, it is between 4 times larger and 4 times smaller.
It is an option of the solver, `neighbour_correction` of `solve_graded_sphere_fft`, for constant cells only. The Error paper has had it since 31 December 2026, as
'constant cells with neighbour correction' (Appendix E, with its cost, limits and earlier work; Sections 8.2, 10 and 11 qualify the advice on degree).
Whole solves at one frequency (`scripts/measure_corrected_solver_times.py`), interpolated to equal error. Each entry is the time, then the
peak memory that the whole solve adds to the process (a dash: not measured on grids so small, or the error not reached):

| contrast | error | corrected constant | linear | quadratic |
| --- | --- | --- | --- | --- |
| x 1 | 1e-4 | 0.34 s, - | 0.77 s, 0.6 GB | 0.93 s, - |
| x 1 | 1e-5 | 1.5 s, 0.7 GB | 3.6 s, 1.8 GB | 2.6 s, 1.5 GB |
| x 1 | 3e-6 | 3.5 s, 1.2 GB | - | 4.7 s, 1.8 GB |
| x 1 | 1e-6 | 7.6 s, 2.1 GB | - | 8.2 s, 2.7 GB |
| x 1 | 5e-7 | 12.7 s, 2.8 GB | - | 11.9 s, 3.5 GB |
| x 8 | 1e-4 | 0.58 s, - | 2.8 s, 1.4 GB | 2.7 s, 1.5 GB |
| x 8 | 1e-5 | 2.7 s, 0.9 GB | - | 9.0 s, 2.5 GB |
| x 8 | 3e-6 | 6.6 s, 1.7 GB | - | 16.1 s, 3.9 GB |

*Where quadratic cells win.* At the standard contrast they become the faster below an error of 7e-7, and below 1.5e-6 if the blocks are taken as free and the solve
alone is counted. At the strong contrast they are still 2.3 times slower at 2.4e-6, the smallest error they reached; from the slopes of the last two grids they would
overtake near 1e-7, which is an extrapolation. The corrected cells took the least memory at every error reached. Their stored kernel is more than ten times smaller than that of linear cells, but
that is not the saving of a whole solve, which is about 2.5 times: the cells' own operators and the working arrays count too.

*What the times depend on.* The corrected cells first lost to linear cells at the standard contrast, because the solver built blocks of four functions and ten sources for
them and used one of each; building only what is used made them about three times faster (2.8 to 3.8) with the same errors. Three fifths to three quarters of a large quadratic solve goes on
its blocks and kernel, a part that has not been trimmed in the same way, and which a sweep of frequencies would share. A sweep has not been timed.

This bears on the Error paper's advice that in a smooth medium effort pays in the degree: on this body that holds only below an error of about 7e-7 at the standard contrast, and lower still at the strong one. Above it, the
corrected constant cells are the cheapest of the four.

*Limits.* A smooth body. On the sharp sphere with volume fractions the order stays one, and the error is a third to two fifths smaller. No proof that the modified equations are
stable; none of the seven cases showed trouble.

*A second body, 31 December 2026* (`scripts/measure_neighbour_correction_irregular.py`). The irregular body of the Integrals paper: three overlapping tilted ellipsoids, no symmetry, one lobe softer than the
background, and contrasts in lambda, mu and rho that vary in different ways, all smooth. No exact solution, so the reference is quadratic cells on 18 across, whose own error is about 3e-6 (2e-5 at four times the contrast):

| $k_Sa$ | contrast | constant, 32 across | corrected, 32 across | order of corrected, 16 to 24 | linear on 16 against corrected, equal unknowns |
| --- | --- | --- | --- | --- | --- |
| 1 | x 1 | 1.0e-3 | 1.9e-5 | 3.83 | 3.9 times larger |
| 3 | x 1 | 4.6e-3 | 3.3e-5 | 3.82 | 2.7 times larger |
| 3 | x 4 | 7.3e-3 | 8.0e-5 | 3.95 | 4.8 times larger |

With the contrast divided by 1e7 the exact first-order field is the reference, and shares nothing with the cells: order 3.84 and 3.95 from 12 to 53 across at $k_Sa=1$ and 3. At $k_Sa=1$ the order between neighbouring grids is erratic there
(3.0 to 5.2), at errors below 2e-5. Times not compared on this body.

*The same correction for linear cells: sixth order, 31 December 2026* (`scripts/measure_corrected_linear_cells.py`; `LinearNeighbourCorrection`; the solver's `neighbour_correction` with p = r = 1). The leading error of
linear cells (eq:size1 of the Error paper) holds second derivatives, and differences of the neighbours' slopes give them to second order. No further unknowns, solves or products. Error, and order from the grid before:

| $k_Sa$ | contrast | linear, 25 across | corrected, 25 across | corrected, 32 across | order, 25 to 32 |
| --- | --- | --- | --- | --- | --- |
| 2 | x 1 | 4.8e-6 | 6.2e-7 | 1.5e-7 | 5.81 |
| 2 | x 8 | 2.5e-5 | 4.7e-6 | 1.1e-6 | 5.74 |
| 2 | x 32 | 5.1e-5 | 1.5e-5 | 3.7e-6 | 5.53 |
| 2 | x -7 | 2.8e-5 | 3.6e-6 | 9.0e-7 | 5.68 |
| 4 | x 8 | 3.8e-5 | 8.1e-6 | 2.0e-6 | 5.76 |

On the irregular body with its contrast times 1e-7 the order is 6.07 and 6.15 at $k_Sa=3$. At $k_Sa=1$ it is 6.33 and then 3.33, at an error of 2e-8; a tighter solver tolerance does not change that; the reason is the position of the grid (see the proof below).

Whole solves at one frequency, seconds at equal error, all three timed in one run:

| contrast | error | corrected constant | corrected linear | quadratic |
| --- | --- | --- | --- | --- |
| x 1 | 1e-5 | 1.6 | 1.8 | 2.7 |
| x 1 | 3e-6 | 3.6 | 3.3 | 4.7 |
| x 1 | 1e-6 | 7.9 | 5.7 | 8.1 |
| x 1 | 5e-7 | 13.0 | 8.1 | 11.8 |
| x 8 | 1e-5 | 2.8 | 6.2 | 9.6 |
| x 8 | 3e-6 | 6.9 | 11.8 | 17.1 |

So corrected linear cells are faster than quadratic ones, also of sixth order, at every error that both reached. Against corrected constant cells they win below about 5e-6 at the standard contrast, and nowhere in the range run
at eight times it. The degree does pay in a smooth medium when both degrees are corrected; what does not pay is a degree raised without the neighbours. One sphere timed. Memory not measured. Second
derivatives from the cell means, or from a mixture that cancels the error of the differences, lower the error by about 30 per cent at most and were not kept.

The lead over quadratic cells (1.4 to 1.6 times) lies in building the coupling blocks. The iterations alone take about the same time, quadratic cells up to 13 per cent less, and quadratic cells need about 30 per cent fewer unknowns: where the blocks are
used again, as for many incident waves, the two should cost about the same (not timed). In the Error paper since 31 December 2026 (Appendix E; Section 8.2 and the conclusions give the advice as three choices: cell size, degree, neighbours).

*Both orders proved, 31 December 2026* (Appendix E of the Error paper, `eq:patternfield` to `eq:cellcondition`; each step checked in `scripts/check_corrected_cells.py`). For a contrast with all its derivatives, vanishing outside the cells and not too soft,
corrected constant cells are of order 4 and corrected linear cells of order 6. The error identity holds with F + M in the place of F. What the cells lose repeats from cell to cell with no mean, so the field it radiates is seen by the cells one order smaller
than it is, and every term beyond the one that M cancels is a product of two such quantities. The same steps give eq:size0 and eq:size1 a remainder of order 2p + 4, which had been missing.

- *Stability has a condition.* A body nowhere softer than its surroundings needs none. Otherwise, for constant cells, 1 + s + (1/3) sum over any set of axes of (s + s g_j s) must stay positive; for linear cells 1 + 1.1 s. It is enough and not necessary: the irregular body
  at four times its contrast fails it for constant cells (-0.32) and behaved.
- *A real limit.* Corrected constant cells are unstable in a very soft body. With both moduli a tenth of the background's the static inverse on 6 cells a side has the norm 5000, against 8 without the correction. Corrected linear cells are as stable as uncorrected ones. The solver
  warns where the condition fails for constant cells (`stability_margin`).
- *The uneven order explained.* The proof puts an integral for a sum over cells. The irregular body has two continuous derivatives only, so that a small part of the error depends on where the grid lies. Averaged with its sign over eight positions, the order is 3.95 to 4.07 for constant cells at
  $k_Sa=1$ and 5.9 to 6.1 for linear cells at $k_Sa=3$. For linear cells at $k_Sa=1$ the scatter is comparable with the mean.

*Is it new?* The kind of result is not. Duan and Rokhlin (2008, Yale report 1401; main sections read) solve the scalar
Lippmann-Schwinger equation in two dimensions on a uniform grid with a fast Fourier product, for smooth media, at orders 4 to 10. Fourth order takes one corrected
weight, that of the singular point itself, and tenth order 25. They say that the approach extends to the kernel 1/r in three dimensions; a kernel as singular as the
strain of a stress, 1/r^3, is not discussed. Wu and Martinsson (2021, arXiv 2007.02512; main sections read) extend it to boundary integrals on curved surfaces, with weakly singular kernels
and a proof; it is not a volume method. Both correct the quadrature of the kernel from its singularity. Here the kernel is integrated exactly, and what is corrected is the
error of the output of a Galerkin scheme, through the contrast. Four searches found neither the elastic case nor this derivation, and they are not a survey. In a
smooth medium the fair rival is therefore a corrected quadrature of high order for the elastic kernel, which the searches did not find, and not linear cells alone.

**Why.** The law is the result most likely to be used by others, and at present it rests on closed-form
constants and measurements. A proof, even for the layer at normal incidence alone, would change what
kind of result it is. The same work would connect the papers to literatures they do not cite, whose
authors are the natural readers and reviewers.

**What must be true.** The law has the shape that duality arguments give for a linear output of a
Galerkin scheme: the error of the output is an inner product of the approximation error of the field and
that of an adjoint field, which is why the order doubles to 2p+2 and why a medium that cannot be
represented caps it at 2r+2. This is a reading, not a proof, and it is unverified. The layer at normal
incidence is the place to start, because there the three-dimensional scheme reduces exactly to a
one-dimensional one (notebook 8), the scalar case is proved (Bannister, Hewett and Gibbs, 2026) and the
constants are known.

**First step.** Write the first-order result as a theorem with its proof: the partial sum of Section
7.3 is already most of one. Then state the second-order term, the relative projection error, in the
language of the adjoint-weighted residual and see whether the measured factor follows.

**What would count as success.** A theorem for the layer with the constants c_p, and a section in the
Error paper that places the law beside superconvergence for integral equations of the second kind and
adjoint error estimation.

**Risks.** The second term's factor is of order one only for a body small against the wavelength, and a
proof may hold only in that limit.

### 10.4 Ranked just below

- **The surface waves of chapter 7.** The one part of the thesis that the 2026 work has not touched, and
  the part of the wavefield that matters most for a layered Earth with a free surface.
- **Gradients in three dimensions.** The adjoint-state gradients exist in 2½-D; the closed-form
  coefficients make the three-dimensional version cheap over a sweep of frequencies.

**Gradients in three dimensions: done for the layered solver, 31 December 2026** (`cubic_scattering/interface_gradient.py`).
`LinearisedScattering` gives the derivative of the scattered field at any receivers with respect to lambda, mu and rho in every cell, with their linear
variation inside it; the gradient of a least-squares misfit; and the product of its Gauss-Newton Hessian with a change of the model.
One more solve, of the transposed equations, serves all the parameters. Multiple scattering and the interface are in it, and nothing is linearised but the change of the model.

- *No new operator.* By reciprocity the transposed coupling is the coupling with the test and source functions exchanged, up to signs and halves on the nine components, as was
  found in 2½-D. The plane-wave parts are the existing classes with the two sizes exchanged, and agree with the transposes to 1e-12 to 5e-12; the stored parts are transposed as they stand.
- *Measured* on the ellipsoid of the comparison with SPECFEM3D at 3.18 Hz, on 12 x 12 x 8 cells of degree one: 1,152 cells and 13,824 parameters (`scripts/measure_interface_gradient.py`):

| | |
| --- | --- |
| Derivative by the adjoint solve against that by a forward solve, one random direction | 3e-11 |
| Central differences of whole solves against it, step 0.4 and 0.2 | 2.3e-4, 5.8e-5: a factor of 4.0, as it should be |
| Time: one solve; one gradient for all the parameters | 96 s; 123 s (13 and 14 products) |
| Error of the single-scattering (Born) gradient, body at half its contrast, data from the whole body | 13 %; its direction has a cosine of 0.993 with the right one |

- *What it does not show.* One body, one wave and one frequency, with noise-free data from the same solver. The Born gradient keeps the interface in the field that
  arrives and in the field sent back; it is wrong by 13 % here, which is modest. The inversions below take a stronger and a slower body; larger ones were not tried.
- *Limits.* Field and contrast of degree 0 or 1 with the matrix-free operator. Receivers must be clear of every cell of the grid, not only of the body. The exchanged products hold as much memory again in mode factors.
- *A small inversion* (`scripts/measure_interface_inversion.py`): the ellipsoid recovered from its scattered field at 32 receivers, for ten P and SV waves and two frequencies (0.95 and 1.59 Hz), with 3 %
  noise. The data come from cells of 0.2 km; the inversion has cells of 0.4 km and 735 unknowns, starts from the two half-spaces alone and is smoothed. Three contrasts at the core: moderate (8 GPa, 0.3 g/cm3;
  single scattering misses its data by 18 %) strong (24 GPa, 0.6 g/cm3; by 55 %) and slow (-12 GPa, -0.3 g/cm3; by 36 %). Misfit over the number of data, then relative error of the model (0.136 is the least these unknowns allow):

| Body (misfit of the truth) | Way | At the true body's misfit | At the least model error | Solves to reach the true body's misfit |
| --- | --- | --- | --- | --- |
| Moderate (1.20) | Single scattering throughout | never: 4.4 at best | 5.89, 0.312 | |
| | Multiple scattering in the data, single-scattering Jacobian | 1.16, 0.262 | 1.09, 0.254 | 320 |
| | Multiple scattering in both | 1.17, 0.266 | 1.09, 0.251 | 1928 |
| Strong (1.23) | Single scattering throughout | never: 20.8 at best | 29.0, 0.452 | |
| | Multiple scattering in the data, single-scattering Jacobian | 1.16, 0.282 | 1.15, 0.278 | 500 |
| | Multiple scattering in both | 1.16, 0.288 | 1.03, 0.257 | 2140 |
| Slow (1.38) | Single scattering throughout | never: 23.3 at best | 38.5, 0.584 | |
| | Multiple scattering in the data, single-scattering Jacobian | 1.28, 0.285 | 1.18, 0.279 | 880 |
| | Multiple scattering in both | 1.20, 0.275 | 1.12, 0.269 | 2352 |

- *What it says.* The predicted data need the multiple scattering. The derivative needs it little: the Jacobian at zero contrast fits the data with as good a model for the fast bodies and a slightly worse one for
  the slow body, for a sixth to three eighths of the solves. The bodies come out in their place, the fast ones too compact, with 1.8 to 2.0 times the true change of mu at the centre.
- *Why the cheap Jacobian is nearly enough* (`scripts/measure_inversion_jacobians.py`). It moves the solution by an amount in proportion to its own error times the residual. At the recovered bodies it is
  wrong by 15, 35 and 45 %, but the residual is only 3 % of that at the start; one step with the exact Jacobian changes the model's error from 0.262, 0.282 and 0.285 to 0.266, 0.290 and 0.275.
- *Does the full Hessian improve the fit?* No (`scripts/measure_inversion_hessian.py`; `hessian` in `interface_gradient.py`). Gauss-Newton leaves out the residual times the second derivative of the data.
  With it the inversions end at the same models: misfits within 0.13 % and errors within 0.0006 at every weight, for 1.8 to 2.0 times the solves. It changes the curvature (at the start of the slow body it is
  negative along one direction) but not the gradient, which decides where an inversion ends.
- *How uncertain is the body?* (`scripts/measure_inversion_uncertainty.py`.) The inverse Hessian at the weight chosen by the misfit is three times too sure (it predicts an error of 0.09 where it is 0.23 to
  0.25), because the weight then says that bodies hardly vary. With the weight that makes the data most probable (1.4 to 1.8, where the true bodies imply 2.5) it predicts 0.28 to 0.33 against 0.23 to 0.29, and
  96 to 98 % of the nodes lie within two standard deviations. The full Hessian changes a typical standard deviation by less than 0.1 %, and single ones by up to 42 % (strong body). Still wrong: the bars are nearly
  uniform while the errors sit in the body (82 to 87 % within two there; the slow body's centre is six away), and the test of all nodes at once fails.
- *What must the error bars know about bodies?* (`scripts/measure_inversion_descriptions.py`; 1701 unknowns in cells of 0.267 km.) On this finer grid the test of all nodes at once passes (0.57 to 1.16, where it was
  12 to 17): the failure came from the coarse nodal model. Taking the body to be smooth, and not only its neighbouring nodes alike, gives the bars nearly the right length (0.26 to 0.28 predicted, 0.22 actual) and 92 to
  98 % within two inside the body. Letting the size of the changes depend on the place, the remedy first thought of, does not pay. Letting the three parameters vary together does: errors of 0.16, 0.16 and 0.13, against
  0.22. The true bodies favour that, as their parameters change in proportion; where they do not (linear theory) it does no harm. Still wrong: bars somewhat short inside and too long outside.
- *Averaging over the numbers of the description* (`scripts/measure_inversion_averaging.py`). Taken at their most probable values, the numbers tie the three parameters too tightly, and the test of all nodes failed for the
  strong body (27). With every correlation matrix equally probable beforehand it gives 1.12, and averaged over the six numbers 0.95 (0.54 and 0.56 for the other two). The bars of the parameters' ratios become 1.3 to 1.5
  times as long and hold. Those of single nodes change by 1 to 2 % only: that they are short inside the body comes from the description, not from its numbers.
- *An outline that the data find* (`scripts/measure_inversion_outline.py`). The description gives a body an inside and an outside: an ellipsoid with a smooth edge, whose centre, half-axes and edge
  the data find, averaged over its fifteen numbers. The model errors fall from 0.16, 0.16 and 0.13 to 0.03, 0.05 and 0.02 for the moderate, strong and slow bodies, which are ellipsoids themselves. Four bodies of
  other shapes, in linear theory, gain 13 to 56 per cent, and a small detached piece is not denied. The bars are now longer inside than outside. They are long enough for the means over cells of the
  moderate and the strong body, and too short for the slow one. Without the average over the numbers the bars are far too short.
- *Why the slow body's bars are too short* (`scripts/measure_inversion_noise.py`). They are 1.3 to 1.8 times too short in each of 15 fresh draws of the noise, so the first was not unlucky. Nearly all of the error
  is the same for all draws, and the largest part comes from the grid of the inversion, which is coarser than the one that made the data. The bars know nothing of it. With that part taken out of the data
  the mean square of error over bar in the cells falls from 2.19 to 0.90 (1 is right).
- *A finer grid* (`scripts/measure_inversion_finer.py`): cells of 0.2 km, 4563 unknowns, with data made anew from cells of 0.133 km. The grid's part of the error becomes four to ten times smaller. The slow body's bars are
  then nearly long enough (mean square of error over bar 2.45 to 1.28). The errors of the moderate and strong bodies fall to a half and less, but their bars fall further and are now 1.4 to 1.5 times too short: what
  remains is the form of the outline's edge, which a control confirms. Next: an edge whose form the data can choose. `LateralOperator(single=True)` keeps the kernels in half the memory.
- *More angles or higher frequencies?* (`scripts/measure_inversion_design.py`, linear theory; `scripts/measure_inversion_angles_frequencies.py`, through the solver.) Nearly all the error is what the data cannot
  show, not noise. Relative error of the model, where a control has the first design's angles and frequencies and as much less noise as the richer design has more data:

| Design | Linear theory | Its control | Through the solver, at the true body's misfit |
| --- | --- | --- | --- |
| 10 waves, 32 receivers, 6 and 10 rad/s | 0.247 | | 0.235 |
| 64 receivers | 0.237 | 0.240 | |
| 50 waves | 0.203 | 0.231 | 0.196 |
| 16 rad/s added | 0.179 | 0.243 | 0.201 |
| 50 waves and 16 rad/s | | | 0.164 |
| 16 and 24 rad/s added | 0.127 | 0.240 | |
| 50 waves, 16 and 24 rad/s added | 0.090 | 0.223 | |

  Both help and they add up; more receivers hardly do. The frequency needs fewer data and solves (540 against 1800). With 16 rad/s alone added, the shell is sharp but a false dip is left at the centre, which
  24 rad/s removes in the linear theory. Not tried: high frequencies without the low ones from a start without a body, noise that grows with frequency, and 24 rad/s through the solver.
- *Written up* in Section 10 of the report `LatexPDFs/reports/AdjointStateGradients`; in no paper.
- *Cost over a sweep.* The set-up (218 s here) serves every frequency; the operator (136 s) and the exchanged products (18 s) are built once a frequency and serve every wave and every step of an inversion.

## 11. Literature to add

Searching the text and bibliographies of the live papers for each of the names below returned nothing,
except where the table says otherwise. Entries marked 'memory' must be verified before they are cited.

| Literature | Works | Bears on | Basis |
| --- | --- | --- | --- |
| Effective media of fine layers | Backus (1962); Schoenberg and Muir (1989) | Direction 10.2 | memory |
| Averaging at material interfaces on grids | Moczo and co-authors (2002); Muir and co-authors (1992) | Direction 10.2 | search |
| Sub-pixel smoothing in electromagnetics | Kottke, Farjadpour and Johnson (2008); Oskooi, Kottke and Johnson (2009) | Direction 10.2 | search |
| Composite voxels in FFT homogenisation | Kabel, Merkert and Schneider (2015); Moulinec and Suquet (1998) for the method itself | Direction 10.2; the voxel method's nearest relative in mechanics | search; memory |
| Superconvergence for integral equations of the second kind | Sloan (1976) and later work | Direction 10.3 | memory |
| Adjoint error estimation | Pierce and Giles (2000); Giles and Süli (2002) | Direction 10.3 | memory |
| Integral equations with FFT in a layered host | Malovichko and co-authors (2017, 2018) | Direction 10.1; the thesis's architecture | search |
| Sweeping and sparsifying preconditioners | Engquist and Ying (2011); Ying (2015); Liu and Ying (2018); Zepeda-Núñez and Zhao (2016) | The thesis's preconditioner; the sweep report cites part of this literature | memory |
| Box integrals | Bailey, Borwein and Crandall (2007, 2010); Ananthanarayan, Pathak and Sharma (2024) | The constants of the Legendre and Coupling papers, and part of the reductions (17.5.3) | read |
| Static images in layered-media Green's functions | Michalski and Mosig (1997) and the discrete complex image literature | The Interface paper, which cites none of it | memory |
| The conjugate-gradient FFT method | Zwamborn and van den Berg (1992) | The lineage of FFT volume integral solvers | memory |

Already cited and to be kept: Bannister, Hewett and Gibbs (2026); Yurkin and Smunev (2023); Shekhar and
co-authors (2023); Kanaun and Levin (2013); Jakobsen (2012); Haines, Hulme and Yu (2004); Brisard,
Dormieux and Sab (2014).

## 12. Smaller items that protect the record

These are not directions. Each is a gap between what the repository says and what it stores.

- **Gate verdicts.** A gate that writes its verdict beside itself, with the date and the commit, can be
  listed and found stale. A hundred of the 102 do not.
- **Two records cited by papers were missing until 26 December.** `scripts/measure_legendre_cell_sweep.json`
  (the Legendre paper's cost per frequency) and `scripts/measure_frequency_sweep_cost.json` (the Coupling
  paper's cost comparison) are now stored, and both papers quote them.
- **The Error paper contradicts itself on trees.** Its abstract says an octree saves at most a factor of
  four in cells; its section on trees says up to four, and up to nine at sixteen times the contrast.
- **The code cited the Error paper by number until 26 December.** It now cites labels, and
  `cubic_scattering/tests/test_paper_citations.py` refuses a number or a label that does not exist.
- **The closed-form block inverses of the Legendre cell** are defined only in
  `scripts/derive_legendre_cell_dynamic.py`, not in the package.
- **The adaptive paper was listed among the live papers until 26 December,** though the Error paper's
  abstract carries its results on degree against cell size and on trees. It is now archived.
- **No packaging and no automatic run of the tests.** There is no `pyproject.toml` and no continuous
  integration, and tests that need `finufft` are skipped silently where it is missing.
- **The archive has no index.** Section 16 and `scripts/survey_notebook_dates.json` are a start.

## 13. How to rerun the checks

All commands are run from the root of the checkout, in the `seismic` environment.

```bash
# The independent check of the error law (Section 8.2): a second or two
conda run -n seismic python scripts/crosscheck_error_law_1d.py

# The cut-cell experiment (Section 8.3): under ten seconds
conda run -n seismic python scripts/measure_cut_cell_1d.py

# The dates of the notebooks (Sections 3.2 and 16); the folders are outside the repository
conda run -n seismic python scripts/survey_notebook_dates.py \
    ~/Documents/WaveTheory-Research/MathematicaSourceCode \
    ~/Documents/WaveTheory-Research/MathematicaSourceCode/GreensTensorCalculations \
    ~/Documents/WaveTheory-Research/MathematicaSourceCode/SphericalProblems

# One notebook of the continuum-limit series
wolframscript -file Mathematica/ContinuumLimit_ErrorConstant.wl
```

Each of the three scripts writes a data file of the same name beside itself. The stored orders are read
from `scripts/compute_convergence_orders.json`. An archive notebook can be read without the front end by
importing it as plain text in `wolframscript`, with the caution of Section 6.4.

The three scripts, their three data files and this note were added by this review.
`scripts/survey_notebook_dates.json` lists the names and dates of the notebooks surveyed, which are kept
outside this repository.

## 14. Glossary

| Term | Meaning |
| --- | --- |
| Reference medium | The layered model, solved exactly; the residual medium is what remains |
| Voxel, cell | One cube of the lattice. Its side is d and its half-width h = d/2 |
| k, kd | The wavenumber, and the wavenumber times the cell side: 2π divided by the number of cells in a wavelength |
| Single-site T-matrix | The map from the field incident on a cell to the sources it radiates when alone in the reference medium |
| Foldy–Lax system | The linear system that couples the cells through the reference Green's tensor |
| Point matching (collocation) | Imposing the equation at the cell's centre and treating the receiving cell as a point |
| Galerkin | Testing the equation against the same polynomials that carry the field |
| Degree p, degree r | The Legendre degree of the field and of the medium in a cell |
| Order | The power of the cell size with which the error falls |
| Relative projection error | The fraction of the squared norm of the medium's profile that polynomials of the cells' degree cannot represent |
| Nonlinear fraction | The share of the response that is beyond first order in the contrast |
| Tiling identity | The form factor of a cube vanishes on the reciprocal lattice, so a layer of cubes radiates as the layer does |
| Moment | An integral over the cell of the Green's tensor, or of one of its derivatives, against a polynomial |
| Laminate (Backus) average | The effective medium of fine layers: harmonic for the stiffness across the layers, arithmetic along them |
| Welded interface | A surface across which displacement and traction are continuous |
| Dirichlet-to-Neumann map | The operator taking the displacement on a plane to the traction on it; the impedance |
| Mie solution | The exact solution for a sphere |
| 2½-D | A two-dimensional medium with a wavefield that spreads in three dimensions |
| Gate | A script that passes or fails |

## 15. References

Entries marked 'bib' are in a bibliography of the repository; the others carry the basis on which they
are given.

- Backus, G. E. (1962). Long-wave elastic anisotropy produced by horizontal layering. *J. Geophys. Res.*
  67, 4427–4440. (memory)
- Bailey, D. H., Borwein, J. M. and Crandall, R. E. (2007). Box integrals. *J. Comput. Appl. Math.* 206,
  196–208; (2010). Advances in the theory of box integrals. *Math. Comp.* 79, 1839–1866. (read)
- Bannister, J., Hewett, D. P. and Gibbs, A. (2026). Acoustic scattering by fractal inhomogeneities via
  geometry-conforming Galerkin methods for the Lippmann–Schwinger equation. arXiv:2602.05005. (bib)
- Brisard, S., Dormieux, L. and Sab, K. (2014). A variational form of the equivalent inclusion method
  for numerical homogenization. *Int. J. Solids Struct.* 51, 716–728. (bib)
- Engquist, B. and Ying, L. (2011). Sweeping preconditioner for the Helmholtz equation: hierarchical
  matrix representation. *Comm. Pure Appl. Math.* 64, 697–735. (memory)
- Giles, M. B. and Süli, E. (2002). Adjoint methods for PDEs: a posteriori error analysis and
  postprocessing by duality. *Acta Numerica* 11, 145–236. (memory)
- Haines, A. J., Hulme, T. and Yu, J. (2004). General elastic wave scattering problems using an impedance
  operator approach, I. Mathematical development. *Geophys. J. Int.* 159, 643–657. (bib)
- Jakobsen, M. (2012). T-matrix approach to seismic forward modelling in the acoustic approximation.
  *Stud. Geophys. Geod.* 56, 1–20. (bib)
- Kabel, M., Merkert, D. and Schneider, M. (2015). Use of composite voxels in FFT-based homogenization.
  *Comput. Methods Appl. Mech. Engrg.* 294, 168–188. (search)
- Kanaun, S. K. and Levin, V. M. (2013). Scattering of elastic waves on a heterogeneous inclusion of
  arbitrary shape: an efficient numerical method for 3D-problems. *Wave Motion* 50, 687–707. (bib)
- Kennett, B. L. N. (1983). *Seismic Wave Propagation in Stratified Media*. Cambridge University Press.
  (memory)
- Kottke, C., Farjadpour, A. and Johnson, S. G. (2008). Perturbation theory for anisotropic dielectric
  interfaces, and application to subpixel smoothing of discretized numerical methods. *Phys. Rev. E* 77,
  036611. (search)
- Liu, F. and Ying, L. (2018). Sparsify and sweep: an efficient preconditioner for the
  Lippmann–Schwinger equation. *SIAM J. Sci. Comput.* 40, B379–B404. (memory)
- Malovichko, M., Khokhlov, N., Yavich, N. and Zhdanov, M. (2017). Approximate solutions of acoustic 3D
  integral equation and their application to seismic modeling and full-waveform inversion. *J. Comput.
  Phys.* 346, 318–339; (2018). Acoustic 3D modeling by the method of integral equations. *Comput.
  Geosci.* 111, 223–234. (search; details to be verified)
- Michalski, K. A. and Mosig, J. R. (1997). Multilayered media Green's functions in integral equation
  formulations. *IEEE Trans. Antennas Propag.* 45, 508–519. (memory)
- Moczo, P., Kristek, J., Vavryčuk, V., Archuleta, R. J. and Halada, L. (2002). 3D heterogeneous
  staggered-grid finite-difference modeling of seismic motion with volume harmonic and arithmetic
  averaging of elastic moduli and densities. *Bull. Seismol. Soc. Am.* 92, 3042–3066. (search)
- Moulinec, H. and Suquet, P. (1998). A numerical method for computing the overall response of nonlinear
  composites with complex microstructure. *Comput. Methods Appl. Mech. Engrg.* 157, 69–94. (memory)
- Muir, F., Dellinger, J., Etgen, J. and Nichols, D. (1992). Modeling elastic fields across irregular
  boundaries. *Geophysics* 57, 1189–1193. (search)
- Oskooi, A. F., Kottke, C. and Johnson, S. G. (2009). Accurate finite-difference time-domain simulation
  of anisotropic media by subpixel smoothing. *Opt. Lett.* 34, 2778–2780. (search)
- Pierce, N. A. and Giles, M. B. (2000). Adjoint recovery of superconvergent functionals from PDE
  approximations. *SIAM Rev.* 42, 247–264. (memory)
- Schoenberg, M. and Muir, F. (1989). A calculus for finely layered anisotropic media. *Geophysics* 54,
  581–589. (memory)
- Shekhar, U., Jakobsen, M., Iversen, E., Berre, I. and Radu, F. A. (2023). Integral equation method for
  microseismic wavefield modelling in anisotropic elastic media. arXiv:2301.12836. (bib)
- Sloan, I. H. (1976). Improvement by iteration for compact operator equations. *Math. Comp.* 30,
  758–764. (memory)
- Ying, L. (2015). Sparsifying preconditioner for the Lippmann–Schwinger equation. *Multiscale Model.
  Simul.* 13, 644–660. (memory)
- Yurkin, M. A. and Smunev, D. A. (2023). Analytical integration of the Green's tensor in the discrete
  dipole approximation. Extended abstract. (bib)
- Zepeda-Núñez, L. and Zhao, H. (2016). Fast alternating bidirectional preconditioner for the 2D
  high-frequency Lippmann–Schwinger equation. *SIAM J. Sci. Comput.* 38, B866–B888. (memory)
- Zwamborn, P. and van den Berg, P. M. (1992). The three-dimensional weak form of the conjugate gradient
  FFT method for solving scattering problems. *IEEE Trans. Microwave Theory Tech.* 40, 1757–1766.
  (memory)

## 16. Appendix: the archive notebooks and their dates

The notebooks of the Green's tensor archive that Section 6 names, with the span of their cell edit times
and the number of edits recorded, which is a rough measure of the work in each. `SymmetriesOfA33Inv.nb`
is in the wider folder. The full list of 205 notebooks is in `scripts/survey_notebook_dates.json`.

| Notebook | First edit | Last edit | Edits | What the outline shows |
| --- | --- | --- | --- | --- |
| `NearFieldGreensTensor.nb` | 26 March 2011 | 21 July 2011 | 775 | The near field of the Green's tensor in spherical Hankel functions |
| `CubeInt.nb` | 30 March 2011 | 24 July 2011 | 160 | A family of integrals over the cube |
| `CubeSurfaceFluxInt.nb` | 13 April 2011 | 25 June 2013 | 455 | Fluxes through the three pairs of faces |
| `CubeInt2.nb` | 18 April 2011 | 4 July 2011 | 355 | Cube integrals with spherical Hankel functions |
| `GDerivatives.nb` | 20 April 2011 | 30 June 2012 | 758 | Derivatives of the Green's tensor |
| `NearFieldCorrectionsOfTheGreen'sTensor.nb` | 24 April 2011 | 21 July 2011 | 120 | Corrections to the near field |
| `GreensTensorMoments.nb` | 8 July 2011 | 30 July 2011 | 1,512 | The moments P, Q, M and N, each by order in the frequency |
| `GreensTensorMoments2.nb` | 10 July 2011 | 31 July 2011 | 441 | Moments of the higher derivatives |
| `MMat.nb` | 14 July 2011 | 4 August 2011 | 125 | The moment M at orders zero and one |
| `QMat.nb` | 15 July 2011 | 2 August 2011 | 390 | The moment Q at orders zero, one and two |
| `Pmat.nb` | 16 July 2011 | 13 July 2013 | 386 | The moment P |
| `A33.nb` | 13 August 2011 | 9 July 2012 | 285 | The block system and its static inverse |
| `A33Static.nb` | 6 August 2011 | 21 July 2013 | 482 | 'The Basic System': blocks A11 to A33 and the inverse |
| `GinSphere.nb` | 9 July 2012 | 9 July 2012 | 310 | The same moment over a sphere |
| `TensorProductOnCube.nb` | 21 July 2012 | 23 June 2013 | 1,804 | Tensor products over the cube |
| `SymmetriesOfA33Inv.nb` | 12 January 2013 | 14 January 2013 | 6,101 | The symmetry pattern of the 27 by 27 inverse |
| `GreensTensorMoments3.nb` | 9 April 2011 | 14 January 2015 | 8,953 | The moments reworked (8,576 of the edits in 2013) |
| `GreensTensorInTetrahedron.nb` | 27 January 2013 | 29 July 2013 | 108 | The Green's tensor integrated over a tetrahedron |
| `CartesianTensorMomentsOnSphere.nb` | 24 June 2013 | 2 July 2013 | 763 | Cartesian moments over a sphere |
| `MomentIntegralsOnACube.nb` | 17 July 2011 | 15 July 2013 | 388 | Moments reduced to the faces; index classes |
| `InvserseOfA33.nb` | 8 July 2013 | 2 July 2016 | 356 | The inverse of the 27 by 27 block |
| `A33InvVersion2.nb` | 22 September 2011 | 31 May 2014 | 204 | A second version of the inverse |
| `A33InvVersion3.nb` | 30 September 2011 | 31 May 2014 | 53 | A third version |
| `GreensTensorMoments6.nb` | 9 April 2011 | 13 September 2014 | 1,029 | The blocks assembled; the source the 2026 moment engine was checked against |
| `SommerfeldIntegrals.nb` | 9 January 2015 | 13 January 2015 | 580 | Wavenumber integrals with Bessel functions |
| `MyFastMultipole.nb` | 12 January 2015 | 12 January 2015 | 87 | A fast multipole experiment |
| `FourierSpaceGreensTensorMomentsOverCube.nb` | 5 April 2011 | 13 January 2015 | 288 | The cube's moments in the wavenumber domain, as a series |
| `GreensTensorMoments8.nb` | 13 June 2016 | 13 June 2016 | 7 | The static moment in closed form and the 9 by 9 block |
| `MyRecursiveHarmonicDerivatives.nb` | 28 June 2016 | 29 June 2016 | 1,241 | Recursions for derivatives of solid harmonics |
| `Acoustic_Tmatrix_Of_Sphere.nb` | 26 June 2016 | 10 July 2016 | 1,352 | The acoustic T-matrix of a sphere |
| `AcousticSystem.nb` | 3 July 2016 | 7 July 2016 | 370 | The acoustic analogue of the block system |
| `GridExperiments.nb` | 9 July 2016 | 9 July 2016 | 91 | A sphere built of cubes |
| `GreensTensorScatteringPaper_Old.nb` | 8 July 2011 | 24 June 2016 | 1,343 | The paper in notebook form, first version |
| `GreensTensorScatteringPaper.nb` | 5 August 2011 | 6 October 2019 | 1,246 | The paper in notebook form (674 edits in 2013, 280 in 2016, 274 in 2019) |
| `_GreensTensor10.nb` | 5 October 2019 | 13 October 2019 | 1,700 | Among the last edits of the archive |

## 17. From the record to three papers

Added 26 December 2026. This section is a plan, and the only part of the note that is one. The structure of
three papers is agreed. Its ten steps (17.7) were carried out by 28 December. On 29 December the author decided not
to submit for now, so what Section 17.9 lists as still to be prepared is parked.

The basis is 'paper' for the claims of Section 17.3, except that the count of 44 of 45 was recounted from
its stored record; sizes, labels, citations and missing files were checked in the sources. Line and page
numbers refer to the repository at `de4f9e4` and go stale at the first edit; the labels do not.

### 17.1 The problem

The papers record the development faithfully, and that is the wrong form for an outside reader, who needs
one claim, the evidence for it and nothing that reads as the history of an argument. The Error paper has
been growing, not shrinking.

| Error paper | 22 November (`404877b`) | 26 December (`de4f9e4`) |
|---|---|---|
| Lines of source | 3,582 | 5,364 |
| Pages | not recorded | 113 |
| Words in the abstract (rough count) | 464 | 806 |

Its two-term section alone runs from page 36 to page 66. Budgets below are therefore fixed numbers of
pages, not fractions of a paper that is still growing.

### 17.2 The three papers

```mermaid
flowchart LR
    E["Error paper<br/>113 pages"] --> P1["1. Error paper<br/>The error is known before the solve"]
    E --> S["Supplementary material"]
    E --> R["Report: small spheres"]
    A["Adaptive paper"] --> AR["Archive: record of the trees"]
    L["Legendre paper<br/>20 pages"] --> P2["2. Integrals paper<br/>The singular integrals are done once"]
    C["Coupling paper<br/>32 pages"] --> P2
    I["Interface paper<br/>37 pages"] --> P3["3. Interface paper<br/>held, not relabelled"]
```

| Paper | The question | The answer | Main text | Appendices |
|---|---|---|---|---|
| 1. Error | How large is the error of a grid of polynomial voxels, and can it be known before solving? | Yes. It is two terms, both computed beforehand, and they choose the degree and the cell size | 42 pages | 10 pages |
| 2. Integrals | Can the singular integrals of touching cells be done exactly, and once for every frequency? | Yes. They are power series in the wavenumber with stored coefficients, accurate to round-off | 34 pages | 4 pages |
| 3. Interface | What replaces them next to a welded interface? | The static image in closed form, then plane waves | As it is | As it is |

The page counts leave out references and declarations. Forty-two pages is the main-text budget agreed on
3 October 2026 for the earlier form of the Error paper; the other figures are proposals.

#### Why the layer law and the three-dimensional law are one paper

An earlier plan, of 22 November, made the layer law a paper of its own and left the three-dimensional law
for later. The evidence since then points the other way.

- **Originality.** Section 7.3 judges the two-term law the most original result of the programme. The
  order 2p+2 is already proved for the scalar equation (Bannister, Hewett and Gibbs, 2026), and the
  layer's constants are the first omitted term of a known series.
- **Use.** A paper on the layer alone would be theory with one sphere as its practical content. The
  sharp sphere, and the choice between degree and cell size, are what a reader can use.
- **Readiness.** The three-dimensional law was held back until it had been measured on larger grids, at
  several frequencies and contrasts and with a second solver. That is done, within the limits of
  Section 17.3.

The layer keeps an essential part. It is the only place where the discretisation error stands alone, so it
calibrates the law that the spheres then test.

#### Why the Interface paper is held and not turned into a report

Section 7.3 calls it the most original of the closed-form papers, and the one with the thinnest literature
beside it. What it lacked on 26 December was an end-to-end use. Since 31 December it has one: the layered solver
built on its integrals agrees with SPECFEM3D on a body across the interface (Section 10.1). It is still held.

### 17.3 What each paper may claim

These are the wordings the evidence supports. A stronger statement needs new work first.

#### Paper 1

| Claim | Limits that must be stated with it |
|---|---|
| On a layer of cubes the order is min(2p+2, 2r+2), with leading error (kd)²/12, (kd)⁴/720 and (kd)⁶/100800 for p = 0, 1, 2 | The order itself is known for the scalar equation. What is added is the constants, the elastic case and the rule for matching field and medium |
| The error of a three-dimensional body is the first-order error plus the nonlinear fraction times the relative projection error of the medium times a derived factor | Derived and measured, not proved. The bodies are radial. To about a tenth while less than a fifth of the response is nonlinear; it overstates the second term by up to 1.6 times at 32 times the standard contrast |
| The factor is known at any frequency | One body. Constant cells tested to 2%; degree-one cells less tightly at k_S a = 4 |
| The law names the better degree in 44 of 45 comparisons | It takes one solve of 64 cells to fix the constant, so this use is 'before the fine solve' and not 'with nothing solved'. Most of the 45 are not close calls |
| At a sharp surface the scheme becomes first order at every degree tried, as the law predicts | **Only for cut cells given the volume fraction of the medium.** In one dimension the harmonic mean of the modulus restores second order (`scripts/measure_cut_cell_1d.json`). In three dimensions the laminate average does not, and constant cells that end at the surface do (Section 10.2) |
| At a surface, degree and cell size are interchangeable | At the standard contrast. At a strong contrast only constant cells keep an admissible medium in a cut cell, because of the Gibbs overshoot |
| Given the same cell mean of the medium, the Galerkin cell of degree one needs 7.5 to 25 times fewer unknowns than the classical point cell | The gain is cheap order. At equal degree the point cell is 1.6 to 1.9 times the more accurate; with the medium sampled at the centres the gain shrinks to a crossover; against point matching of the same order it is about 1.4 times |

**An inconsistency to fix.** The abstract (line 66) says an octree saves 'at most a factor of four in
cells'. The section on trees (line 3337) says up to four, and up to nine at sixteen times the contrast.

#### Paper 2

| Claim | Limits that must be stated with it |
|---|---|
| The self block of the degree-one cell is exact at every power of the wavenumber, on six constants | A uniform contrast in the cell |
| The blocks of touching cells are accurate to 5.4e-16 to 3.6e-15 | The static block, degree one and two, at corner and edge contact, against a forty-digit reference. Since 29 December that reference covers face contact too (4.7e-16 and 3.1e-15), and the self cell is judged against the derivatives in the offset (3.1e-16 and 1.4e-15; worst single term 1.2e-14, `scripts/audit_self_face_contact.json`) |
| The two-centre series cannot supply them: it diverges at face contact and does not converge at edge contact | It does converge, algebraically, at corner contact |
| ~~A sweep costs 2.3 to 5.2 times less than quadrature over 256 frequencies, and 7.9 to 16.5 times less over 1,024~~ Withdrawn on 29 December. Over 1,024 frequencies the series costs 1.2 to 1.4 times less than quadrature; over 256 it costs 2 to 3 times more | The old figures timed a quadrature that integrated the static part of each touching block again at every frequency, and formed the distant blocks one offset at a time. Neither is needed. Cells of degree one, the blocks alone, without the solve and without the table computed once for every model. Stored in `scripts/measure_sweep_against_fastest_quadrature.json` |
| The response of a whole model expands in powers of the frequency, one static solve per power | One body, the graded sphere: 8e-8 to 2e-7 at 12 cells across with degree-two cells |

### 17.4 Paper 1: where everything goes

Source: `LatexPDFs/PolynomialVoxelError/PolynomialVoxelError.tex`.

#### 17.4.1 The new contents

| New section | Pages | Made from |
|---|---|---|
| 1. Introduction | 3 | Section 1 |
| 2. Setting: the two bases, the cells and the system | 3 | Sections 2 and 9 |
| 3. The layer, where the error stands alone | 11 | Sections 3 to 8 |
| 4. A graded sphere converges at the layer's orders | 3 | Section 10 |
| 5. The error of a body in two terms | 6 | Sections 12.1 to 12.4 and 12.6 |
| 6. The second term at any frequency | 3 | Section 12.5 |
| 7. A sharp surface, and the limit of strong contrast | 4 | Section 12.8 |
| 8. Degree or cell size, chosen beforehand | 4 | Sections 12.9, 12.10 and 13 |
| 9. What the Galerkin cell gains over point matching | 2 | Section 11 |
| 10. Discussion, with what is and is not established | 2 | Sections 15 and 16 |
| 11. Conclusions | 1 | Section 17 |
| **Main text** | **42** | |

#### 17.4.2 The move list

'Supplement' means the supplementary file of the journal version. Pages are those the section occupies now.

The line numbers are those of the paper at commit 36cb792, before anything was moved.

| Now | Label | Lines | Pages | Goes to | What happens |
|---|---|---|---|---|---|
| Abstract | | 30–79 | 1 | Abstract | Rewrite to 250 words: the question, the two terms, the test, the use |
| 1 Introduction | `sec:intro` | 81–315 | 5 | New 1 | Keep the problem, the two bases, why it is hard, the answer. The coupled-dipole history (232–263) and the elastic counterparts (264–276) become one paragraph each. Error estimation for adaptive cells (277–301) is cut to the scalar analysis and one sentence on trees. 'What makes the experiment exact' (213–231) goes to new 3 |
| 2 Setting | `sec:setting` | 318–456 | 3 | New 2 | Keep; condense the origin of the kernel (338–399) |
| 3 Thin-layer expansion | `sec:continuum` | 457–494 | 1 | New 3 | Keep |
| 4 Specular sums | `sec:point` | 495–554 | 1 | New 3 | Keep whole |
| 5 Tiling identity | `sec:tiling` | 555–656 | 3 | New 3 | Keep whole |
| 6 Convergence | `sec:convergence` | 657–907 | 4 | New 3 and supplement | Keep the experiment, second order and the closed-form error (657–726, 900–907). The law for any pair of waves, the first-order reading and the lattice test (727–899) go to the supplement. **The code cites these equations: see 17.4.4** |
| 7 Legendre moments | `sec:fourth` | 908–1062 | 3 | New 3 | Keep the orders and the constants c_p; one table in place of two |
| 8 Heterogeneous layer | `sec:hetero` | 1063–1296 | 5 | New 3 | Keep the medium that varies within a cell and which basis sets the error (1152–1255). The stratified model (1063–1151) becomes a paragraph with its table in the supplement. The stratified background (1256–1296) becomes a paragraph |
| 9 Galerkin cells | `sec:cells3d` | 1299–1329 | 1 | New 2 | Merge |
| 10 Sphere | `sec:sphere` | 1330–1460 | 3 | New 4 | **Keep whole.** This is the practical demonstration in three dimensions |
| 11 Galerkin gain | `sec:gain` | 1461–1715 | 5 | New 9 and supplement | Keep the like-for-like comparison (1561–1609) with `tab:equalacc` or its figure, not both. One sentence each for the centre-sampled reading, equal degree and equal order. The rest to the supplement |
| 12.1 to 12.4 | `sec:born`, `sec:factor`, `sec:rest`, `sec:factor3d` | 1716–2027 | 6 | New 5 | Keep, with `tab:twoterm`. `tab:t2factor` and `tab:t2factorfft` become one |
| 12.5 Any frequency | `sec:factorfreq` | 2028–2449 | 7 | New 6, appendix and supplement | Keep the origin (2030–2065), the factor (2112–2168), its test with `tab:factorfreq` (2169–2229) and Figure `fig:twotermlaw`. What a cell loses (2066–2111) to an appendix. Density (2230–2265), `tab:twotermfreq` and the degree-one test (2358–2444) to the supplement, one sentence each in the text |
| 12.6 Nonlinear fraction | `sec:nu` | 2450–2506 | 1 | New 5 | Keep |
| 12.7 Third and higher terms | `sec:higher` | 2507–2667 | 3 | Supplement | One sentence stays: the third term has a closed-form factor, higher ones are not derived |
| 12.8 Sharp surface | `sec:jump` | 2668–3045 | 7 | New 7 and supplement | Keep the overtaking on solved grids with `tab:sharpsolved`, the scalar comparison, degree one with `tab:sharpdeg1`, and strong contrast with `tab:strongcontrast`. The Gibbs overshoot becomes a paragraph. `tab:secondenergy`, `tab:sharpcontrast` and the overshoot figures by degree to the supplement |
| 12.9 Degree or cell size | `sec:degree` | 3046–3238 | 4 | New 8 | Keep, with `tab:degreelaw` and `tab:degreebudget` |
| 12.10 Trees | `sec:trees` | 3239–3354 | 3 | New 8 and supplement | One paragraph stays: what a tree saves, that it saves no time, that mixed degrees gain only on small trees. The seven findings to the supplement |
| 13 Matching the bases | `sec:which` | 3355–3375 | under 1 | New 8 | Merge |
| 14 Small spheres | `sec:spheres` | 3376–3755 | 7 | A new report, `LatexPDFs/reports/SpherePacking/` | A question of its own with a complete answer. One sentence stays in the discussion |
| 15 Discussion | `sec:discussion` | 3756–3907 | 3 | New 10 | Keep where the error lives and what each basis is for, and Figure `fig:convergence` (moved to new 3). Rewrite the limitations, which mix the state of October with that of December |
| 16 What is established | `sec:status` | 3908–4020 | 2 | New 10 and supplement | A short table of claims, evidence and limits stays; the full list to the supplement |
| 17 Conclusions | `sec:summary` | 4021–4166 | 3 | New 11 | Rewrite to one page. The list of scripts at the end goes with Appendix J |
| A Experiments | `app:experiments` | 4168–4257 | 2 | Appendix (2 pages) | Keep: it is what makes the tests reproducible |
| B Further tests | `app:legendre` | 4258–4369 | 5 | Supplement | |
| C Stratified background | `app:strat` | 4370–4571 | 3 | Supplement | |
| D Near field, march, sharp sphere | `app:sphere` | 4572–4755 | 3 | Supplement | |
| E Voxel solver | `app:solver` | 4756–4856 | 2 | Appendix (2 pages) | Leave out the product for cells of several sizes (4832–4856), which goes with the trees |
| F Point cell | `app:pointcell` | 4857–4965 | 3 | Supplement | It supports the gain of new 9. The code cites it: see 17.4.4 |
| G Scattering series | `app:borndefect` | 4966–5119 | 2 | Appendix (2 pages) | Keep: the derivation of the projection-error law |
| H Other methods | `app:related` | 5120–5197 | 2 | Supplement | |
| I Cost | `app:cost` | 5198–5258 | 2 | Supplement | |
| J Evidence | `app:evidence` | 5259–5336 | 2 | Appendix (1 page) and supplement | A table of result, script and data file for the main text only |
| Declarations | | 5337–5364 | | Keep | Unchanged |

The appendices of the new paper are then A (2 pages), what a cell loses at a finite frequency (3), E (2),
G (2) and J (1): 10 pages.

#### 17.4.3 Literature to add

No live paper cites any of these. Each must be read at its source before it is cited; Section 11 marks which
of them were given from memory.

| Work | Where it belongs |
|---|---|
| Kottke, Farjadpour and Johnson (2008); Oskooi, Kottke and Johnson (2009) | New 7: averaging the medium at a cut cell, and how second order is recovered |
| Kabel, Merkert and Schneider (2015) | New 7: laminate cells in the mechanics of composites |
| Backus (1962); Moczo and co-authors (2002) | New 7: the same average in seismology |
| Sloan (1976); Pierce and Giles (2000) or Giles and Süli (2002) | New 1 and 5: why the order of a far field doubles, and errors weighted by an adjoint |

#### 17.4.4 References that will break

- **Labels cited by the code.** Since 26 December the package, the tests, the scripts and
  `LatexPDFs/README.md` cite the live papers by label, which survives a move within a paper. A label that
  leaves the paper fails `test_paper_citations.py`. The slab reading the solver uses, `eq:firstorder`, is now in
  the supplement, and the test reads the supplement too.
- **The adaptive paper** read nine labels from the Error paper's `.aux` file. It is archived with those
  numbers frozen in its PDF, so cutting the Error paper no longer affects it.
- **Orders of convergence.** The paper reads 275 of them from the registry (`\ord` and its relatives).
  They are computed, never typed: each must move with its table. `scripts/convergence_orders.yml` also names
  the labels they serve.
- **Paths.** `scripts/plot_error_law_figures.py`, `plot_equal_accuracy.py`, `measure_two_term_fft.py`,
  `write_graded_sphere_figure_data.py` and the registry write to or read from the paper's `figures` folder.
  Keep the folder and its name.

### 17.5 Paper 2: where everything goes

Sources: `LegendreCellTMatrix.tex` (959 lines, 20 pages) and `ExactCouplingIntegrals.tex` (1,407 lines, 32
pages), called L and C below. Line numbers are those of commit `bd8f811`. The Coupling paper's folder is the
home of the merged paper, because two plotting scripts write to it and it holds more of the text.

The main texts together now fill about 41 pages. The budget is 34, so about seven go. Most of them are
said twice today: the two introductions, the two derivations, the two accounts of a sweep and the two
discussions.

#### 17.5.1 New contents

| New section | Pages | What it says |
|---|---|---|
| Abstract | | 250 words. The question, the exact series, the accuracy with its limits, the cost, the sphere |
| 1. Introduction | 3 | Why double integrals are worth having; why cells that fill space cannot avoid the singular ones; the answer; what is new |
| 2. The cells, the blocks and the series in the wavenumber | 4½ | One governing equation, one block, one series, and the master integrals that every later section uses |
| 3. One cell | 6 | Six constants, the radiation, the cube group, the inverse, the static channels |
| 4. Why the two-centre expansion cannot supply the neighbours | 3 | The condition, the test, the result |
| 5. Cells that touch | 4½ | What the power basis costs, and the evaluation that avoids it |
| 6. Verification | 3 | One section for the cell and the blocks |
| 7. Cells that do not touch, and the cost of a sweep | 3 | The series for distant cells; one account of every cost |
| 8. A graded sphere | 5 | Power by power, then as a section in time and slowness |
| 9. Discussion | 2 | Closed forms or quadrature, the fast multipole method, limits |
| **Main text** | **34** | |
| Appendix A. The cube group and Schur's lemma | 4 | As it is |
| Supplement | about 9 | See 17.5.2 |

Three things differ from the outline of 26 December.

- **One cell now comes before the two-centre expansion.** The argument about neighbours then runs without a
  break: the expansion fails, the closed forms lose digits, the stable evaluation recovers them. In the earlier
  order the single cell stood in the middle of it.
- **The master integrals move to Section 2.** The self block and the touching blocks are both built from them.
  At present L refers to C for them, and C introduces them only when it measures their conditioning.
- **There is a supplement,** as Paper 1 has. Without one, those pages of method would have to be deleted. Its
  length is an estimate.

#### 17.5.2 The move list

| Now | Label | Lines | Goes to | What happens |
|---|---|---|---|---|
| L abstract, C abstract | | L 32–64, C 35–70 | Abstract | Rewrite: about 1,030 words become 250 |
| L 1 Introduction | `sec:intro` | L 77–114 | New 1 | What an integral equation offers and costs becomes one paragraph |
| | | L 116–130 | New 2 | Two sentences: the strain is an unknown of its own, because a derived strain loses the order (cite Paper 1) |
| | | L 132–148 | New 1 | Merge with C 85–98: one paragraph on the gain of 7.5 to 25 times |
| | | L 150–167 | New 1 | Becomes one item in the list of what is new |
| C 1 Introduction | `sec:intro` | C 98–108 | New 1 | Keep: closed forms once, against quadrature at each frequency |
| | | C 110–129 | New 1 | Keep: cells that fill space touch 26 neighbours; the closest prior work |
| | | C 131–147 | New 5 | Opens that section, with the boundary-element comparison of C 1271–1277 |
| | | C 149–178 | New 1 | Five contributions, the first of them now the single cell. The paragraph on organisation goes |
| L 2 The cell | `sec:cell` | L 171–235 | New 2 | Keep the equation, the nine-component form and Figure `fig:ls9` |
| | | L 237–296 | Supplement | `tab:strainmodel`, `tab:strainlayer` and their text |
| | | L 298–313 | New 3 | Keep: the 36 unknowns and `eq:t36` |
| C 2 The blocks | `sec:blocks` | C 182–226 | New 2 | Keep, with Figure `fig:block` |
| | | C 228–264 | New 2 | Keep: the series, the universal moments, moving derivatives |
| L 3 The series | `sec:series`, `sec:moments` | L 317–354 | New 2 | Merge with C 228–246. `eq:kseries` and C's `eq:blockpowers` are the same formula: state it once |
| C 4 (part) | `sec:conditioning` | C 432–451 | New 2 | The master integrals, `eq:boxI` to `eq:lineL` |
| L 4 Six constants | `sec:constants` | L 358–396 | New 3 | Keep whole, with definitions of the static constants added (17.5.3) |
| L 5 The cube group | `sec:group` | L 400–544 | New 3 | Keep, with Figure `fig:blocks` |
| | | L 546–605 | New 3 | Keep the Schur complement and `tab:inverse` |
| | | L 607–658 | New 3 | Keep whole: the Eshelby channels, the average of the shear channels, `tab:channels` |
| C 3 Two-centre expansion | `sec:twocentre` | C 268–402 | New 4 | **Keep whole,** with both figures and `tab:twocentre` |
| C 4 Conditioning | `sec:conditioning` | C 406–430 | New 5 | Keep the condition number, shortened |
| | | C 453–467 | New 5 | Keep: what the power basis costs, and where |
| | | C 469–502 | New 5 and supplement | One paragraph stays with the cause. The four-way experiment, A to D, goes to the supplement |
| C 5 Stable evaluation | `sec:marching` | C 506–532 | Supplement | One sentence stays: marching the recurrences fails in a band next to the singular point |
| | `sec:legendre`, `sec:far`, `sec:pyramids` | C 534–616 | New 5 | **Keep whole.** This is the method |
| C 6 Verification | `sec:reference` | C 623–655 | New 6 | Keep the reference and its three checks |
| | `sec:accuracy` | C 657–722 | New 6 | Keep `tab:accuracy`, self and face contact, the complete blocks and reciprocity. The term-by-term account (C 683–695) to the supplement, one sentence in the text |
| L 6 Checks | `sec:checks` | L 662–702 | New 6 | Keep `tab:checks`, less the rows that check L against C |
| C 7 Cells that do not touch | `sec:multipoles`, `sec:routes` | C 726–847 | New 7 and supplement | One paragraph stays: which route is used where, and why the order of a Gauss rule must grow with the frequency. The rest, with `tab:distant`, to the supplement |
| | `sec:sweep` | C 849–937 | New 7 | Keep the series, the stopping rule in two sentences, the two tiers of one-off cost and `tab:sweep` |
| L 7 Discussion | `sec:discussion` | L 706–723 | New 7 | Merge into the same account of cost |
| | | L 725–748 | New 3 | What the closed inverse buys: one paragraph, with the plain statement that a library solver is faster (0.10 ms against 0.26 ms) |
| | | L 750–760 | New 7 | Range of the truncated series: keep, shortened |
| | | L 762–772 | New 3 | Merge with L 607–619, which says the same |
| | | L 774–778 | New 9 | Limits: uniform contrast, degree one |
| C 8 The graded sphere | `sec:sphereseries` | C 944–1095 | New 8 | Keep, with Figure `fig:sphere` and both tables |
| | `sec:taup` | C 1097–1252 | New 8 and supplement | Keep the question, the plane-wave form, the sweep, Figure `fig:taup`, `tab:taup` and what the section shows. The continuation to complex directions and the cell moments (C 1124–1160) to the supplement |
| C 9 Discussion | `sec:discussion` | C 1256–1277 | New 5 and 9 | Two sentences stay in 9 |
| | | C 1279–1331 | New 9 | Keep the five properties, one or two sentences each. The adaptive cubature test (C 1299–1311) in full to the supplement |
| | | C 1333–1349 | New 9 | One paragraph on the fast multipole method. The outlook on octrees goes: Paper 1 has the measured result |
| L Appendix A | `app:group` | L 818–953 | Appendix A | Keep whole, with `tab:vectors` |
| Data availability | | L 780, C 1351 | New | One table of result, script and data file, as in Paper 1 |
| Acknowledgments, declaration | | L 790–814, C 1378–1402 | Keep | They differ in one sentence, the list of checks. Its wording is the author's to choose |

#### 17.5.3 What reading the two papers side by side found

**Errors and overstatements, to be put right in the merge**

1. **Three constants are defined in no live paper.** L gives the static channels on χ₁, χ₀ and Λ 'of' C, but the
   text that defined them left C on 9 October. From the stored exact blocks
   (`ExactCouplingIntegrals/data/site_blocks_exact.txt`):
   Λ = [ln(1+√2) − ½ ln(2+√3)]/π, χ₁ = (1 − 2√2 + √3)/π + 2Λ and χ₀ = (2 − 3√2 + √3)/(5π) + Λ.
   These reproduce the stored coefficients of E_g, T_2g, A_2u and E_u exactly. For the same reason L's
   references to C for the single-site equation and for the static entries now lead nowhere.
2. **The accuracy claim is wider than its evidence.** C's abstract says that the touching blocks are accurate to
   5.4e-16 to 3.6e-15. That is the static block at corner and edge contact, the only two the forty-digit
   reference covers. Self and face contact are compared with quadrature, and only for degree one until 27
   December, when degree two was added: the worst terms are 1.2e-14 and 5.5e-14. *Closed on 29 December*: at face
   contact no static term is a distribution, contrary to what the paper then said, so the forty-digit reference was
   extended to it; the self cell has the reference of Section 17.5.3.
3. **The time and slowness section with degree-two cells does not come from stored coefficients alone.** The
   abstract says that 'the same coefficients' give it, and the text that every block comes 'from the same
   coefficients'. For degree two the four touching blocks were integrated by quadrature at each frequency.
   *Since 29 December* the paper also has an irregular body (`sec:irregular`) whose touching blocks of degree two
   all come from the stored table.
4. **The two papers put quadrature differently.** L says that ordinary quadrature 'cannot evaluate' the singular
   integrals. C shows that quadrature with Duffy's transformation does, and is about three times the more accurate
   at degree two. One paper must say both. The case for closed forms is that they are done once and need no
   calibration.
5. **Two costs for one block.** The text of `sec:sweep` gives 0.3 ms against 9 ms; `tab:distant` gives 0.8 to
   1.1 ms against 12 to 28 ms. The first pair has no record and goes.
6. **Figure `fig:taup` falls on the last page of C,** after the references.

**Numbers that had no stored record**

Eight results rested on output that was never kept. On 27 December the five scripts that only printed were made to
write a data file beside themselves and rerun, and a sixth was written for what had no script.

| Result | Script, with its `.json` beside it | What the rerun gave |
|---|---|---|
| `tab:strainlayer` | `measure_derived_vs_independent_strain.py` | The table, digit for digit |
| `tab:twocentre` | `measure_touching_multipole_series.py` | The table, digit for digit |
| `tab:accuracy`, rows 2 and 3 | `gate_galerkin_corner_reference.py` | The Legendre basis to within 0.3e-16. Quadrature gives 8.6e-16 to 2.5e-15, not 5.4e-16 to 1.3e-15: its last digit depends on the order in which the library sums |
| Self and face contact | `audit_self_face_contact.py` | Degree one: 2.0e-15 and 1.7e-14. Degree two, not measured before: 1.2e-14 and 5.5e-14 |
| `tab:distant` and the degree-two routes | `measure_distant_cell_blocks.py` | The times, to within about a half for most entries, and the same ranking. The largest errors are larger than printed; see below |
| `tab:accuracy`, row 1; the experiment A to D; marching | `measure_power_basis_conditioning.py`, new | See below |
| 998 s in the power basis; the factor of 2.3 | None | Both go |

The power basis loses what the paper says it loses: 2.8e-13, 1.1e-13, 3.0e-11 and 4.1e-12 against 2.3e-13, 9.4e-14,
1.7e-11 and 5.5e-12, and 2.1e-12 on the piece farthest from the singular point. Three statements about the cause
and the remedy were not reproduced and must change in the merge.

- **It is the moments that cost the digits, not the weights.** The paper says that rounding the weights alone costs
  three digits. Rounding the weights alone gives 1.1e-15; rounding the moments alone gives 8.0e-14. The terms that
  are summed add up in magnitude to 1.0e5 times the piece when the boxes are anchored at the singular point, to
  7.8e3 with the piece's own moments, to 65 in local powers and to 2 in the Legendre basis. Those four numbers
  explain the errors 1.1e-12, 6.7e-14, 5.2e-16 and 1.3e-16, and are the clearest way to put the argument.
- **The moments do not reach 2e19.** The largest that carries a weight on that piece is 1.4e3.
- **The band where marching fails is wider, in the scheme as rewritten here.** Backward marching on a face is at
  round-off from two side lengths. The paper says from 1.73, where the rerun is still wrong by 3.6e-3 or more from
  a starting degree of 70. Forward marching loses up to 2e-12 by degree 8, far less than the 1e-9 to 2e-8 of the
  paper, but no face between one and two side lengths away is at round-off in either direction. On an edge the
  forward loss at 2.45 lengths is 8e-9, not 1e-7. The first script is lost, so the differences cannot be traced;
  the conclusion, that marching gives no complete scheme, stands.

The errors of the distant blocks need four corrections. At degree one the largest are 4.1e-15 (Gauss), 1.4e-14
(multipole series) and 9.4e-15 (its piecewise form), all at k_S h = 2, against 1e-15, 8e-15 and 3e-15 in the text;
the series in k reaches 5.1e-13 at sixty-four cells, not 2e-13. At degree two the text calls 2e-14 the largest error
of any route; the series in k reaches 4.7e-14 at offset (4,3,2) and k_S h = 0.5.

The times of the time and slowness section (37 and 24 minutes) were taken on a different computer from those of
`tab:sweep`: the paths in `scratch/taup/` show it. They are either timed again or left out.

**What the box-integral papers already contain**

Both papers were read in full on 27 December, in the authors' own copies of March 2020; the second of these corrects
three printed equations, (10), (14) and (15). They work on the unit cube, with two means: B_n(s), of the power s of
the distance from a corner, and Δ_n(s), of the power s of the distance between two points of the cube, in n
dimensions. The comparisons below were computed at 38 digits (`scripts/check_box_integral_literature.py`).

| Ours | Theirs | Verdict |
|---|---|---|
| The simplest moment of the self cell, the mean of 1/r between two points of it | Δ₃(−1), closed form in 2010, Eq. (17) and Table 6; ours is 32 Δ₃(−1) on the cell of side 2 | Published |
| The six constants 1, π, √2, √3, ln(1+√2), ln(2+√3) | Δ₃(−1), Δ₃(1) and Δ₃(3) are printed on them. Their formula (55) with Theorem 4 implies them for every odd power from −1, though the papers do not single the six out | Published in substance, for plain powers of the distance |
| The even powers of the distance are rational | Stated in both papers | Published |
| Volume to faces by the divergence theorem | 2007, Eqs. (7) and (8), by the same theorem | Published |
| The face recurrence in the power of the distance, down to the arctangent | 2010, Eq. (37), with the starting value (42) | The same, for a square face |
| The step that takes one power of y and z off a face | 2010, Eq. (38) | The same, for first powers only |
| Closed form as hypergeometric values | 2007, Eq. (9), for the square; 2010 proves that B_n(s) and Δ_n(s) are sums and products of such values for whole s and n up to 4. For the cube and any s, Ananthanarayan, Pathak and Sharma (2024, arXiv 2301.13436, read 29 December) | Published for the unit cube without weights. Ours: every face integral is one Appell F₂, for any monomial and sides, by its double integral |
| 1/r between two boxes, a monomial of any degree on each | Hackbusch (2002, Computing 68, 193), Kirchhart and Weniger (2020, arXiv 2012.10304) and Bornemann (2022, Proc. R. Soc. A 478, 20220254), found 29 December; Bornemann and Kirchhart read, Hackbusch only through them | Published, touching and coincident cubes included, with a note that the terms cancel. Ours: every odd power of the distance, the derivatives as distributions, the elastic tensor, and an evaluation that is stable in double precision. The Integrals paper now says so |
| Monomials of any degree, and boxes of unequal sides | Not in the box-integral papers: their weights are products of distinct coordinates, each to the first power | Not in these papers |
| Derivatives of the distance up to the fourth, taken as distributions: the elastic tensor | Not there | Not in these papers |
| Two cells that touch | Not there. The 2007 paper lists other offsets of the fixed point as an open problem, and refers elsewhere for points on distinct sides of a cube | Not in these papers |
| Rounding of the closed forms in double precision, and the Legendre basis | Not there: they evaluate at 500 digits | Not in these papers |

What follows for the merge:

- **The six constants cannot be presented as a discovery.** The section should open with these papers and then say
  what is added: that the same six suffice for every polynomial weight of degree one and every derivative the
  elastic tensor needs, through the sixth power of the frequency. The abstract may keep its sentence, since it
  states what the coefficients are and not that the constants are new.
- **Our first static entry gives the reader a check.** Δ₃(−1) = [6 − 10π + 6√2 − 12√3 + 30 ln(1+√2) +
  30 ln(2+√3)]/15 = 1.88231... is their published value, written on our constants.
- **The reductions are credited, not claimed.** Euler's identity on a homogeneous function is their divergence
  theorem. Ours extend their recurrences to all monomials and to unequal sides.
- **The claims that carry the paper stand against these two:** the touching cells, the elastic tensor, the loss of
  digits in the power basis with its cure, and the coefficients used over a sweep.
- **Cite the 2010 paper for Δ values.** It repairs the 2007 value of Δ₂(−1). The 2007 paper appeared in 2007, not
  2006. Both name Anderssen and co-authors (1976) as the origin of the subject and Robbins (1978) for the mean
  distance in a box. The 1976 paper has since been read in full. It gives the mean distance from a corner in closed
  form for one, two and three dimensions, the last as √3/4 + ln((1+√3)/√2) − π/24, and the mean distance between
  two points for one and two dimensions only; for the cube it has a number, 0.66167. Robbins (1978), which gives the
  closed form for the cube, is held by JSTOR alone and was not read, so the merged paper does not cite it. Nor was
  Borwein, Chan and Crandall's paper on higher dimensions (2010) read.

**Symbols that mean two things**

| Symbol | Meanings |
|---|---|
| Λ | The static constant (L); the Legendre moments Λ[k] (C) |
| **K**_ac | Tested against L_a with source L_c (L); with source monomial m_c (C). They agree for degree one with a uniform contrast |
| W | The cross-correlation; the metric of reciprocity; the wavelet |
| ρ | Density; the ratio 2√3 h/R; a distance from the singular point |
| κ | The condition number; 2√3 k_S h |
| γ | β/α; a multi-index; coefficients |
| D, T, P | The contrast, the T-matrix and the propagator; representation matrices and reduced coefficients |

The labels `sec:intro`, `sec:discussion` and `eq:umoment` occur in both papers. `eq:umoment` is one definition: L's
is C's at zero offset.

#### Parametric differentiation: what it gives (29 December 2026)

`Mathematica/CubeIntegrals_Tests.wl` tests every closed-form integral of the Integrals paper (43 tests, all passing; the
notebook of the same name is saved with its results). Its part 6 asks whether differentiating a closed form in a parameter
gives the higher ones. It does, in three ways.

| Parameter | What a derivative does | Verdict |
|---|---|---|
| The scale of an axis | Brings down x² and lowers the power of the distance by two, so four starting integrals for each total degree give every monomial of that degree | Exact, and a short proof that six constants are enough. Not a way to compute: at x⁴y⁴z² r⁻³ the formula has 1.3 million terms against 2061 by the recurrences, and it loses digits no less |
| The distance of a face | Lowers the power of the distance on the face by two | Exact, and one more check of the recurrences |
| The offset between the cells | Lowers one index of a repeated antiderivative of the power of the distance | The useful one. One scalar function for each pair of monomials gives all 41 static terms at self, face, edge and corner contact. The delta functions of the self cell come out by themselves: nothing is moved from the kernel to the weight and no plane delta is written |

The offset route agrees with the forty-digit reference at corner, edge and face contact to the 22 digits stored, for the 350
pairs of functions of degree two. In the self cell, where that reference does not exist, it now supplies one: the static
blocks of the stable evaluation agree with it to 3 × 10⁻¹⁶ (degree one) and 1.4 × 10⁻¹⁵ (degree two), and quadrature to
8 × 10⁻¹⁶ and 1.4 × 10⁻¹⁵ (`scripts/audit_self_face_contact.py`). The Integrals paper describes the route in its Section 2 and uses it in Section 6. It reproduces the constants
of the single-cell channels to 50 digits. It is a way to derive and to check, not to evaluate in double precision: for cells
two widths apart its largest term is already up to 10⁶ times the sum. Differentiating in the offset is not new in itself:
Bornemann (2022) reports that Trott obtained the force between two cubes so in 2012.

#### 17.5.4 What the merge touches outside the text

- **Code.** No script, test or index cites a label of either paper, so no label can break the code.
  `scripts/derive_legendre_cell_dynamic.py` writes into L's `data` folder and must write into C's;
  `test_paper_citations.py` lists both papers by name.
- **Bibliography.** The merged paper cites 41 works. Fourteen entries come over from L; the entries for Foldy
  (1945) and Yurkin and Smunev (2023) differ between the two files and must be compared with the source.
- **Citations.** The Error paper and its supplement cite the two papers ten times and the Interface paper fourteen.
  All become one entry, `NestorIntegrals2026`. The Error paper says 'companion papers' twice.
- **Literature to add.** Box integrals (Bailey, Borwein and Crandall, 2007 and 2010) are the nearest relatives of
  the six constants and neither paper cites them. Read on 27 December; what they contain is in 17.5.3.
- **Provenance.** Keep L's credit to the unpublished notebook of 2011 to 2012 (L 488–496 and 768–770).
- **The Legendre paper** is archived with its PDF as it stands, as the adaptive paper was.

#### 17.5.5 Order of work for step 8

Each part leaves every document building and is committed on its own.

1. Store the records that are missing. Done on 27 December (17.5.3). The orders of `tab:strainlayer` are still
   typed; they go into the registry when the table moves.
2. Read the box-integral papers. Done on 27 December (17.5.3).
3. Set up the merged file and its supplement, and move the text with no rewriting beyond labels, symbols and
   the bibliography. Done on 27 December: `PolynomialCubeIntegrals.tex` (46 pages, 38 of them before the declarations and appendix) and `Supplement.tex` (7), both
   in the Coupling paper's folder; the two old papers are unchanged. A script assembled them from the line ranges
   of 17.5.2 and checked that every line of both papers is either moved or on the list of what goes.
   - *Not where the list put them.* L 345–354 (the moments of the self cell) opens the section on the six
     constants, not New 2. C 1124–1131 stays in New 8, because three later passages rest on `eq:weylamp`. C
     1256–1269 stands whole in New 9 until part 5.
   - *Left for parts 4 and 5.* The two abstracts and the two introductions follow one another; Data availability
     is still two lists; and the statements that the reruns contradict are unchanged. Comments that begin with
     TO REWRITE mark each such place in the source.
   - *Symbols.* The static constant Λ is now χ₂, defined with χ₁ and χ₀ in `eq:staticconstants`; the ratio ρ of
     17.5.3 is ζ, and the distance from the singular point is |**t**| or d₀; the multi-index γ is **n**; the metric
     of reciprocity is **H** and the wavelet φ; 2√3 k_S h is x_S; the representation matrices are calligraphic, and
     the reduced coefficients P and Q are **Â** and **B̂** (still P and Q in the data file). `eq:kseries` is stated
     once, for any offset, and the sphere's series uses it.
   - *Bibliography.* `PolynomialCubeIntegrals.bib` holds the 44 works cited. Foldy (1945) was checked with
     Crossref, and Yurkin and Smunev (2023) at the source: pages 67–71 of the Bremen Zoom Workshop.
   - *Orders.* Those of `tab:strainlayer` are now computed, and equal the typed ones.
   - *The declaration.* Its list of checks is the two papers' lists joined. The author confirmed the wording on 28 December.
4. Rewrite Sections 2 to 5, then 6 to 8. Done on 28 December (42 pages, the discussion ending at the top of page 35).
   - *Section 2.* The kernel at a point is **P** throughout, as in the Error paper. The Green’s tensor is written as a
     series in the wavenumber, so one equation, `eq:kseries`, serves one cell, touching cells and distant ones. The
     reductions are credited to the box-integral papers, with what is added to them.
   - *Section 3.* The section on the six constants opens with the published value 32 Δ₃(−1) and says what the elastic
     cell adds. The two paragraphs on Eshelby’s form are one, as are the two lists of what the inverse buys.
   - *Section 4.* Kept, but the test is described as the mildest case, 1/r, and not as the behaviour of every block.
   - *Section 5.* The cause of the lost digits is a table of four sums of magnitudes with the errors they predict.
   - *Section 6, Supplement S2 to S4.* Every number is now that of the stored records. Self and face contact are
     reported at degree two as well.
   - *Section 7.* One account of the cost, in three parts: once for every model, once for each grid, at each frequency.
     The separate series for distant cells was `eq:kseries` over again and is gone. The recovery of the whole cost was
     put at 870 to 1860 frequencies because the degree-one model was charged with the degree-two moments; with its own
     251 s it is about 160. Times with no record are out (0.3 ms against 9 ms, 998 s, the factor 2.3).
   - *Section 8.* The times taken on another computer are out (37, 24 and 66 minutes, 13 and 37 s). The text says that
     cells of degree two integrate their four touching blocks at each frequency. The results are unchanged.
   - *Supplement S5.* Errors and times are those of the rerun of 27 December.
5. Rewrite the introduction, the discussion and the abstract. Done on 28 December (40 pages, the main text ending on
   page 32, inside the budget of 34).
   - *Abstract and introduction.* One of each in place of two. Quadrature with Duffy’s transformation is said to evaluate
     the singular integrals well; the case against it is that it is repeated at every frequency and that its order must be
     calibrated. A paragraph on what was known names the box integrals, the cuboid inclusion and the electromagnetic work.
   - *The digits lost* in the power basis are two to four, by the stored records, and not four to five.
   - *Discussion.* It says first what the closed forms do not offer, accuracy beyond that of quadrature, then the four
     properties that recommend them. Five limits are stated. The two exact values of the face example agree to eight
     digits in the stored record, not to 1e-13.
   - *Data availability* is one table of results, scripts and stored files.
6. Change the Error paper's citations and archive the Legendre paper. Done on 28 December. The Error paper and its
   supplement cite `NestorIntegrals2026` and speak of one companion paper. The Legendre paper is in
   `LatexPDFs/archive/LegendreCellTMatrix`, its text and PDF unchanged; its three data files are in the Integrals
   paper's folder, where `derive_legendre_cell_dynamic.py` now writes them, and a rerun to the sixth power
   reproduces them byte for byte. The Coupling paper followed it the same day,
   once the Interface paper no longer cited it (step 9 of 17.7).

### 17.6 What leaves the papers

| Material | Where it goes | Why |
|---|---|---|
| Small spheres in place of cubes | A new report | A separate question. The result is that spheres do not beat constant voxels |
| The tree experiments | The adaptive paper, archived, as their record | The law predicted each outcome and none recommends the tree |
| The gradient hierarchy in detail | Supplement of Paper 1 | It supports one sentence, the gain of 1.4 times |
| Readings of the slab's solution | Supplement of Paper 1 | The package uses them, so they must stay findable |
| Withdrawn and corrected results | `LatexPDFs/README.md`, as now | History |

### 17.7 Order of work

Each step leaves every document building, and is committed on its own.

1. **Store the missing evidence.** Done on 26 December. `scripts/measure_frequency_sweep_cost.py`,
   `scripts/measure_legendre_cell_sweep.py` and `scripts/measure_galerkin_near_blocks.py` (the 3,802 s table)
   each write a JSON beside themselves, all three were rerun, and both papers quote the stored numbers. Three
   costs in the Coupling paper still have no record: the 998 s of the power basis, the factor of 2.3 saved on
   the table, and the 0.3 ms against 9 ms for one block of cells that do not touch.
2. **Change numbered citations to labels** in the code, the tests and the index (17.4.4). Done on 26 December.
3. **Freeze the adaptive paper** with its PDF as it stands. Done on 26 December: it is in
   `LatexPDFs/archive/AdaptiveOctree/`.
4. **Move the small spheres** to their report, with their five tables and their scripts named. Done on
   26 December: `LatexPDFs/reports/SpherePacking/`, which also takes the matching item of `sec:status` and the
   passage of the conclusions. The Error paper went from 113 to 105 pages.
5. **Set up the supplement** of Paper 1 and move the material of 17.4.2 into it unchanged. Done on 26 December:
   `LatexPDFs/PolynomialVoxelError/Supplement.tex`, 43 pages, and the paper went from 105 to 69. The main text was
   not rewritten; where text left, a short passage states the result and points to the supplement. Left for
   step 6: 'What a cell loses' is still in `sec:factorfreq` and not yet an appendix, the short table of claims,
   evidence and limits in `sec:status` is not written (a paragraph stands in for it), and no two tables have been
   merged.
6. **Rewrite Paper 1** to the contents of 17.4.1: sections 5 to 8 first, since they carry the claim, then
   the layer, then the introduction, conclusions and abstract. New Sections 5 and 6 were done on 26 December
   (numbered 12 and 13 at the time): six pages and three and a
   half, against budgets of six and three. 'What a cell loses' is now an appendix; the two tables of the
   factor are one, `tab:t2factor`, and the older dense and direct values are in the new Supplement section
   `sec:twotermdetail`. The dense values for degree-one cells were corrected on the way (1.073 to 1.066 and
   1.356 to 1.342): `scripts/measure_t2_law_3d.py` read the exact second-order term at a step of the
   contrast too small for it. New Sections 7 and 8 were done the same day (then 14 and 15): four pages
   and under three, against budgets of four each. The claim of first order at a sharp surface is limited to
   cut cells given the volume fraction, or the projection, of the medium; the one-dimensional measurement
   stands beside it, and the laminate average in three dimensions is named as open. 'Matching the bases' is
   now `sec:which` within new Section 8, and what the two sections dropped is in the Supplement,
   `sec:jumpterm` and the new `sec:degreedetail`. New Section 3, the layer, was done the same
   day: the six old sections are its six subsections and keep their labels. It is about fourteen pages
   against a budget of eleven, one and a half of them Figure `fig:convergence` and the paragraph on what makes
   the experiment exact, which moved in from the Discussion and the introduction. The two tables of the errors
   by degree are one, `tab:layererrors`; the orders of `tab:graded` now come from the registry; and the checks
   of the graded construction are in Supplement `app:legendre`. New Sections 2, 4 and 9 were done
   the same day, at about 2.9, 3.6 and 1.8 pages against budgets of three, three and two. The setting takes in
   the Galerkin cells (`sec:cells3d` is gone) and states the integral equation, `eq:ls`; the derivation of the
   kernel and its figure are the new Supplement section `sec:kernelorigin`. The graded sphere is kept whole, with
   the errors of its four voxels in one table, `tab:spherevoxels`, in place of numbers in the text. The gain
   now follows the choice of degree and keeps its figure; its table and the experiment in full are in Supplement
   `sec:gaindetail`. The sections now have the numbers of 17.4.1, 2 to 10. The paper is at 63 pages and the
   Supplement at 50. New Sections 1, 10 and 11 and the abstract were done on 27 December,
   which completes the step: just under three pages, two and under one, against budgets of three, two and one,
   and an abstract of 250 words, each formula counted as one. The introduction has one paragraph on the
   coupled-dipole method and its elastic counterparts, and one on polynomial cells and what is known of their
   error; the longer accounts, with every citation, are in Supplement `app:related`. The old `sec:status` is now
   part of the discussion and holds the short table of claims, evidence and limits, `tab:claims`. The limitations
   are those of December. The abstract no longer gives a figure for the cells that an octree saves: it said at
   most a factor of four, where the Supplement has up to nine at sixteen times the contrast, and
   `sec:severalsizes` now gives both. The main text ends on page 44 against a budget of 42, the excess being the
   layer's; the paper is at 57 pages with its appendices and the Supplement at 54.
7. **Read and cite** the works of 17.4.3. Done on 27 December for the Error paper. Read at the source and cited:
   Backus (1962), Moczo and co-authors (2002), Kottke and co-authors (2008, in its preprint), Oskooi and
   co-authors (2009), and Pierce and Giles (2000). Not read, so not cited: Kabel and co-authors (2015), which is
   closed, and Sloan (1976), whose publisher's page could not be opened. In place of the first, Lendvai and
   Schneider (2024, doi 10.1002/nme.7459) is open and was read. It bears on Direction 10.2: with laminate voxels
   and exact normals the effective stress is about ten times more accurate at plane interfaces oblique to the
   grid, but still converges at first order, where in electromagnetism the same kind of average gives second.
   `sec:overtaking` now reports both. The success hoped for in 10.2, an order rising from 1 towards 2, is
   therefore less likely than that section supposed. (29 December: so it proved for every average tried; cells that end
   at the surface do restore it, Section 10.2.) The paper is at 59 pages, and its main text ends on page 45.
8. **Merge Paper 2** to the contents of Section 17.5. The outline and the move list were drawn up on
   27 December from a full reading of both papers; the parts of the step are in 17.5.5. Done on 28 December.
9. **Update the Interface paper's** citations, and nothing else in it. Done on 28 December: thirteen places,
   each checked against the text of the Integrals paper, which has what is cited. The Coupling paper is now in
   `LatexPDFs/archive/ExactCouplingIntegrals`, its text and PDF unchanged.
10. **Bring the index into line:** titles, dates and statuses. Done on 28 December. The note on measuring an
    order of convergence was missing from the index and is now in it.

### 17.8 Checks

Before a step counts as done:

- every document builds with no undefined reference or citation;
- `python scripts/compute_convergence_orders.py --check` passes;
- every table and figure that moved has the text that explains it beside it, in the paper or the
  supplement;
- every number in an abstract is found in a table or a stored file.

Before either paper goes out:

- the main text is within its budget and the abstract within 250 words;
- a reader can say after one page what the question is, why it matters and what the answer is;
- each claim carries the limits of Section 17.3;
- figures are legible in greyscale;
- the orders of convergence are still read from the registry.

**Run on 28 December, on the Error and Integrals papers.** What passed: both build with no undefined reference; every
measured number in the two abstracts was traced to its table and, where it has one, its stored record; the claims carry the
limits of Section 17.3; the orders come from the registry; every figure was drawn in grey and read. What was put right:

- *The Integrals abstract* had 277 words and did not say that its cost figures are for cells of degree one. It has 250
  and says so.
- *Four tables of the two supplements* were mentioned nowhere in the text around them: `tab:spheregraded`, `tab:higher`,
  `tab:strainlayer` and `tab:distant`. Each now has its explanation, and the cost of the routes for distant cells, which
  only the table gave, is stated.
- *Two figures.* The legend of `fig:convergence`(d) ran across the frame, and three labels of the sphere diagram lay on
  lines. The scripts of the sphere diagram and of the section in time and slowness now name their font; before, it
  depended on the machine they were run on.
- *The Error paper* referred its reader to a Data availability section that it did not have. It has one.

`test_abstracts.py` and `test_paper_figures.py` hold all but the last. The main text of the Error paper ends on page 45,
against a budget of 42, and stays so: decided on 28 December, the journal having no page limit. That of the Integrals
paper ends on page 32, against 34.

**Against the guides for authors, the same day.** Both guides were read in full. Already met: the abstract, keywords and
highlights; numbered sections; tables without vertical rules; embedded fonts; the title of the declaration of AI
assistance. What was put right, and is now held by `test_journal_rules.py`:

- *Numbering.* Equations and tables of the appendices are numbered by appendix, (A.1) and Table A.1. Two tables in each
  paper were first mentioned out of the order of their numbers; the early mention now names the section.
- *End matter.* It stands between the appendices and the references, the acknowledgments last. The table of the scripts
  behind each result in the Integrals paper is now its Appendix B.
- *References.* Journal names are abbreviated, DOIs were added after a search of Crossref, preprints are marked as such
  with their DOI, and the companion papers read 'unpublished results' in place of a date. Three works cited as preprints
  have since been published and are cited so: Ambikasaran et al. (2016), Gopal and Martinsson (2022) and Costabel (2023).

### 17.9 Decisions still open

1. **What becomes of the adaptive paper.** Decided on 26 December: archived, as the record of the tree
   experiments.
2. **Whether to test the laminate average at a cut cell before Paper 1 is written.** Decided on 26 December:
   not first. The paper claims first order only for cut cells given the volume fraction, or the projection,
   of the medium, and names the laminate average as open. The test stays worth doing, and could only add to
   the section on sharp surfaces: the cheapest first step is a layer of cubes whose faces lie inside the
   cells (Section 10.2). Whether the cell blocks accept the anisotropic contrast it needs has not been
   checked.
3. **Journals.** Decided on 28 December: Paper 1 to the Journal of Computational Physics and Paper 2 to Wave Motion,
   Paper 1 first because Paper 2 cites it for its motive. Neither guide sets a page limit; the Journal of Computational
   Physics says that its editors may ask for a shorter version. Both ask for an abstract of at most 250 words, 1 to 7
   keywords and 3 to 5 highlights of at most 85 characters each. Still to be settled or prepared before sending:
   - *Title page*: the corresponding author's email and full postal address, which the journal publishes.
   - *Data*: a deposit for each paper is built by `scripts/assemble_paper_repo.py` and was tested in a clean environment on
     28 December. Still to do: choose the data repository, upload, and put the DOI in each paper's Data availability
     section, which now points to the GitHub repository.
   - *Files*: the declaration of competing interests, made with the publisher's own tool; each figure as a separate file;
     a caption for each supplement; the sources with the PDF. Neither guide mentions LuaLaTeX, which both papers need.
   - *Settled on 28 December*: both papers state that there was no funding, in the guides' own sentence. The use of an AI
     tool for the diagrams stays in the declaration and is not repeated in the captions, though the guides ask for it.
   - *Wave Motion only*: a cover letter of under a page, a biography of at most 100 words and a photograph.
4. **The titles.** Paper 1 can keep its title. Paper 2 needs one that covers the single cell as well as the
   coupling. Decided on 28 December: 'The Singular Integrals of Polynomial Cubes for Elastic Waves: Exact, and
   Computed Once for Every Frequency'. The others considered: 'Polynomial Cubes for Elastic Waves: the Single Cell and Its Neighbours in Closed
   Form'; or the Coupling paper's present title, 'The Coupling Integrals of Polynomial Cubes in Closed Form', if
   the self block is counted as a coupling.

Settled, and not to be reopened by this plan: mixed degrees are not to be built into the matrix-free
product; a body without radial symmetry is dropped as a task; the sphere stays in Paper 1.
