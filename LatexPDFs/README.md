# Documents

Every paper, report and note of the project, with its status and what it established. Dates are the last
change to the source. Each document builds in its own folder with `lualatex`, `bibtex`, `lualatex`,
`lualatex`, or from the root of the checkout with `envs/latex-run.sh LatexPDFs/<Paper>/<Paper>.tex`, which does
the same in a Docker image with a fixed TeX Live and fonts (`envs/latex/Dockerfile`).

Statuses:

- **live**: a paper of the current series, kept consistent with the code.
- **report**: a finished study of a method, with its tests and a verdict; it records what was true when it was written, and the warnings
  below say where that has since changed.
- **archived**: material taken out of a paper and kept as a record, not as a paper.
- **retired**: superseded, never to be edited.
- **note**: a short working piece, usually one derivation or identity.

Equations, sections and tables of the live papers are cited by the label they carry in the `.tex` file, such as
`eq:errorR`, because a number changes when something is moved. A label of the Error paper may be in the paper or
in its supplement, `PolynomialVoxelError/Supplement.tex`, and a label of the Integrals paper in
`ExactCouplingIntegrals/PolynomialCubeIntegrals.tex` or in the `Supplement.tex` beside it. A paper and its supplement
read each other's numbers, so build the paper, then the supplement, then both again.

## Withdrawn or corrected results

Read these before relying on any number from an older document.

- **The exact closure is not the more accurate single site everywhere** (11 November 2026). On the graded
  sphere the exact uniform-strain closure is 7 to 11 times more accurate than the package's cube T-matrix
  (Error paper, `sec:gaindetail`). In reflection from a coarse uniform slab it is the reverse: with three planes
  of voxels, k_S d = 0.2 to 1.0, the exact closure's R_PP error against the exact layer is about 6 times
  the package T-matrix's (1.8e-3 to 4.6e-2 against 2.7e-4 to 8.1e-3). The exact closure's error there is
  the paper's collocation law, sinc(kh)/sinc(2kh) - 1 = (k_P d)^2/8 + ... (`eq:errorR`), met to 0.01% at weak
  contrast and to 0.6 to 1.5% at the full contrast. The package's form-factor corrections cancel most of
  that error in reflection and enlarge it in transmission (Error paper, `sec:convergence`). Because the law is
  known it can be divided out of the amplitude (`eq:firstorder`, the slab solver's readout since that date): the
  closure's error is then 1.1e-5 to 7.7e-4, 11 to 24 times smaller than the package T-matrix's.
- **Periodic-slab results before 11 November 2026 carry three defects of the slab solver**
  (`cubic_scattering/slab_scattering.py`, `cell_averaged_lattice.py`), all corrected on that date;
  `cubic_scattering/tests/test_slab_convergence.py` holds the current figures. Slab reflection errors
  quoted between 15 September and 31 October 2026 (4e-4 to 8e-3) were, besides, the package T-matrix's.
  - *The reflection was read from point sources.* Each cell's source was summed as a point at its centre,
    which leaves out the factor sinc(k_z h) of the kernel's cell integral: with the exact closure the error
    was (k_P d)^2/6 where the paper's scheme has (k_P d)^2/8. The factor is now applied whenever the exact
    closure is the single site the readout is now a named choice (`slab_readout.exact_site` in
    `cubic_scattering/numerics.yml`): `symmetric`, the geometric mean of the incident and outgoing modes'
    cell factors, which gives (k_P d)^2/8 and keeps the reflection matrix reciprocal (the outgoing factor
    alone makes the two conversions differ by 1% to 3%); or `first_order`, the configured one, which
    integrates the first-order term exactly over every cube and leaves an error of second order in the
    contrast, 60 to 230 times smaller on the test slab.
  - *The same-plane kernel at normal incidence removed the wrong self term.* The lattice sum over the
    other cells of a plane is the plate's field less the cube's own integral. The kernel removed the
    package T-matrix's self term instead, whose real part does not change with frequency: 0.4% off at
    k_S h = 0.1 and 9% at 0.5. Every normal-incidence result on the exact cell-average route carried it;
    on the test slab it put the full-contrast R_PP error 4.6 to 6.5% below the law, where it is now 0.6
    to 1.5% below.
  - *Oblique incidence was solved on the wrong lattice wavevectors.* The periodic kernels were built at
    the lattice's own Bloch points whatever the incident wave, so an oblique wave that does not fit the
    lattice a whole number of times was wrapped round it with the wrong phase; and the specular average
    left the wave's lateral phase in, a factor sin(M k_x d/2) / (M sin(k_x d/2)) for M cells across (0.980
    on the four-cell test slab at 30 degrees, zero when the lattice holds a whole wavelength). Oblique
    results depended on M: on one plane the R_PP error moved between 1.4% and 2.0%, and the R_SS error
    near the P critical angle read 25% where it is 3.6%. The kernels are now built at the wave's lateral
    wavevector, and every entry of the oblique P-SV matrix follows its first-order law to 5e-4 at the
    full contrast. Ocean-bottom results at oblique incidence used this solver.
- **The Galerkin cell's gain over the classical point cell, restated** (31 October 2026). Earlier versions
  of the four live papers said the cell of degree one needs 6.6 to 24 times fewer unknowns than the
  classical point cell. That point cell used the package's cube T-matrix, whose far-field form-factor
  corrections make its error 7 to 11 times larger than the uniform-strain closure itself, and sampled the
  contrast at the cell centres. Measured again with the closure done exactly (Error paper, `sec:gain` and
  `app:pointcell`): given the same cell mean of the medium, the Galerkin cell needs 7.5 to 25 times fewer
  unknowns, growing as the three-quarters power of the accuracy asked; sampled at the centres, whose error
  on smooth bodies largely cancels the point cell's own, the two need about the same down to a crossover.
  At equal degree the point cell is 1.6 to 1.9 times the more accurate on a sphere.
- **Sphere comparisons before 20 September 2026** used a Mie arbiter with three sign errors. The
  verdict that followed their fixing, that the cell-average propagator is better only in the Rayleigh
  regime, did not survive the far-field fix of 29 September either. On a body without a staircase the
  matched pairing converges at second order at k_S a = 0.5 and 1 while the point propagator stalls near
  0.9% (`reports/SphereMieArbiter`, revised 31 October 2026).
- **Voxel-sphere far fields computed before 29 September 2026** through `foldy_lax_far_field` counted
  the incident plane wave's linear variation twice, an error of about (k a)^2: 1.1% at k_S a = 0.5 and
  4.6% at k_S a = 1.

## Live papers (this folder)

| Folder | Title | Date | What it establishes |
|---|---|---|---|
| `PolynomialVoxelError/` | The Error of Polynomial Voxels for Elastic Waves | 28 Dec 2026 | Order min(2p+2, 2r+2) on a layer, with closed-form constants; the collocation error for any pair of incident and scattered waves in closed form, and its reciprocal reading (`eq:pairlaw` and `eq:pairsym`, met by a lattice of cubes to one part in a thousand), and the reading that removes it (`eq:firstorder`); in 3-D a two-term error known before the solve; the gain over point matching (7.5 to 25 times fewer unknowns like for like, growing as the three-quarters power of the accuracy asked); the point cell in closed form (`app:pointcell`). Its supplement, `Supplement.pdf`, holds the derivations, tests and records that support the paper, among them the law for any pair of waves (`sec:pairlaw`), the third-order term (`sec:higher`), the trees (`sec:trees`) and the list of scripts (`sec:scripts`) |
| `ExactCouplingIntegrals/` (`PolynomialCubeIntegrals.tex`) | The Singular Integrals of Polynomial Cubes for Elastic Waves: Exact, and Computed Once for Every Frequency | 28 Dec 2026 | The Integrals paper. The self block of a Legendre cell on six constants at every power of the frequency; touching blocks exact, and accurate to round-off at edge and corner contact against forty digits; one series for every block, 7.9 to 16.5 times cheaper than quadrature over 1024 frequencies; a graded sphere power by power. It merges the Legendre-cell and coupling papers. Its supplement, `Supplement.pdf`, holds the experiments on rounding and on distant cells |
| `InterfaceCouplingIntegrals/` | Coupling Integrals of Polynomial Cubes at a Welded Elastic Interface | 31 Dec 2026 | The static image in closed form and plane waves for the rest; the static and order-omega^2 parts computed once for every frequency; a body across the interface compared with SPECFEM3D |

Beside the papers, `ConvergenceOrders/` (21 Dec 2026) is a note, *Measuring an Order of Convergence*: the estimates behind
every order the papers quote, what each assumes and where each fails.

## `archive/`

| Folder | Status | Date | Contents |
|---|---|---|---|
| `CartesianMultipoleHierarchyArchive/` | archived | 9 Oct 2026 | The field expanded about the cell centre, closed-form single sites of the elastic cube; superseded by the Legendre expansion. `JCP/` holds the earlier combined paper as submitted |
| `LegendreCellTMatrix/` | archived | 28 Dec 2026 | *The Single-Site T-Matrix of a Legendre Cell in Closed Form*, as it stood on 31 October. Merged into the Integrals paper, which corrects it: the six constants are those of the published box integrals, and quadrature does evaluate the singular integrals. Frozen: its source builds in place last at commit 6581f5d, and the data files it names are now in `ExactCouplingIntegrals/data` |
| `ExactCouplingIntegrals/` | archived | 28 Dec 2026 | *The Coupling Integrals of Polynomial Cubes in Closed Form*, as it stood on 26 December. Merged into the Integrals paper, which is right where a number differs: two to four digits lost in the power basis, not four to five, and the errors and times of the reruns. Frozen: its source builds in place last at commit 6261690; four of its five figures stay in the live folder, which uses them |
| `AdaptiveOctree/` | archived | 26 Dec 2026 | *Degree or Cell Size? Choosing Polynomial Voxels for Elastic Waves by an Error Known before the Solve*, as it stood on 21 December. The full record of the tree experiments, with nine tables of trees: a tree grown by the two terms of the error with no solve, first order at a surface that cuts the cells, an exact matrix-free product for a tree, what a tree saves. The Error paper carries its results on degree against cell size and a summary of the trees (`sec:degree`, `sec:trees`). Frozen: its PDF gives the Error paper's equation and table numbers as they were at commit 5091dfd, the last at which its source builds in place |
| `OctreeRefinementArchive/` | archived | 9 Oct 2026 | The octree material removed from the Error paper: blocks between unequal cells, refinement by the two-term error estimate |
| `GradedVoxel/` | retired | 15 Oct 2026 | Galerkin cubes with polynomial field and contrast; its results moved into the Error and Integrals papers. Never edit |
| `TMatrixPointVsGalerkin/` | archived | 16 Jun 2026 | Point-source against body-force Galerkin single sites of one cube, judged against the equal-volume Mie sphere and the layer reflectivity, with its evidence harness (`evidence/`). Superseded by the Error paper, `sec:gain`: its verdict (the point model suffices, the Galerkin closure is dominated) compares one cube with a sphere, uses the package cube T-matrix and predates the corrections listed above. Built with biber; the PDF is the record |

## `reports/`

Technical reports of the stratified-background programme.

| Folder | Date | What it records |
|---|---|---|
| `AdjointStateGradients/` | 1 Jan 2027 | Waveform-inversion gradients through the Foldy–Lax solve: one extra Krylov solve per source, frequency and transverse wavenumber; the Born limit is Dietrich and Kormendi's. Section 10: three dimensions, with the layered Galerkin solver, and small inversions: what multiple scattering, the full Hessian, more angles and higher frequencies are worth, error bars for the bodies, and an outline that the data find |
| `ContrastSourceVIE/` | 16 Jun 2026 | Background and literature: the contrast-source volume integral equation, FFT acceleration, the seismic grid T-matrix |
| `DirectionalSweepSolver/` | 27 Sep 2026 | The propagator's product as alternating-direction partial-wave sweeps, lateral (k_x, k_y) and in depth (Kennett) |
| `EwaldIntraPlanePropagator/` | 16 Jun 2026 | Coupling within a depth plane of a stratified medium: conditional convergence, cured by Ewald summation |
| `FirstOrderContrastOperator/` | 26 Sep 2026 | The matrix-vector wave equation as a route to the single site and to a laterally coupled Dirichlet-to-Neumann march, and what it buys |
| `GlobalMatrixMethod/` | 14 Sep 2026 | The stratified reference solver, and the source as a jump in the six-component state |
| `IntraPlaneSpectralSweep/` | 26 Jul 2026 | The same-depth lattice sum by directional residues; its equivalence with Kambe's |
| `MultiscaleBackground/` | 26 Jul 2026 | A multiresolution background inside a Krylov solve, assessed: the proposed direction conflicts with inexact-Krylov theory, and the idea has been done |
| `SolverHardwareScaling/` | 31 Oct 2026 | The FFT sphere solver measured on Graviton CPUs and an A10G: the Krylov basis was allocated in full (fixed); the GPU forms the product 15x (complex128) to 50x (complex64) faster; complex64 solves cost nothing in accuracy; the kernel stage for many CPU cores, the solve for a GPU |
| `SphereMieArbiter/` | 31 Oct 2026 | The voxel T-matrix of a sphere against exact Mie; a T-matrix and its propagator must close on the same quantity, the condition for the scheme to converge at all (revised for the sign fixes, the far-field fix and the exact single site) |
| `SpherePacking/` | 26 Dec 2026 | Small elastic spheres in place of cubic voxels, on a sphere with a sharp surface: each needs its quadrupole, and the packing then has the error of constant voxels at 2.8 times the unknowns, at every contrast once the rule for its contrast and the packing are right. Taken out of the Error paper |
| `SpherePlaneWaveResponse/` | 19 Sep 2026 | The plane-wave content of the Mie field on planes bounding the sphere, in closed form |
| `StratifiedComposition/` | 27 Sep 2026 | Composing the stratified and lateral propagators: reciprocity gates and the source convention |
| `WrapperProblem/` | 14 Sep 2026 | The 9x9 wrapper problem resolved: three defects, the gates to 1e-15 |

## `notes/`

| Folder | Date | Contents |
|---|---|---|
| `basic_equations/` | 7 Mar 2026 | The governing equations and the free-space Green's tensor, extracted from the 1996 thesis |
| `cubic_tmatrix/` | 10 Mar 2026 | The Rayleigh-regime T-matrix of a cube with the full Green's tensor. For the uniform-strain closure exact at every frequency, see the Error paper, `app:pointcell` |
| `coupled_foldylax/` | 26 Jul 2026 | The coupled Foldy–Lax T-matrix extended to resonance in density and both moduli |
| `mode_converted_reflections/` | 12 Jun 2026 | Mode-converted specular reflections and evanescent incidence in the periodic slab solver. Its sphere comparison predates the corrections above |
| `nearfield_verification/` | 9 Mar 2026 | The elastodynamic near-field Green's tensor, derived and verified |
| `psvsh_optical_theorem/` | 25 Sep 2026 | The P-SV-SH optical theorem: forward amplitude, flux weights, extinction |
| `psvsh_reciprocity/` | 25 Sep 2026 | P-SV-SH reciprocity: mode conversion, flux normalisation, the T-matrix metric |
| `psvsh_unitarity/` | 25 Sep 2026 | P-SV-SH unitarity: energy flux, open channels, the Kennett recursion |
| `spatial_scattering_series/` | 31 Dec 2026 | The series of the Error paper, `app:borndefect`, in space: what is scattered twice at one point, the parameters that absorb it for the bulk and the shear modulus, and what the shape of the body leaves |
| `spectral_9x9/` | 9 Mar 2026 | The 9x9 lattice propagator by horizontal residues |
| `fragments/` | 7 Mar, 25 Sep 2026 | Two short write-ups (the spectral Green's tensor checked by inverse FFT; the horizontal Green's tensor by Cartesian residues) and a bibliography on the Redheffer star product |

## `references/`

Third-party papers kept beside the documents for reading. Git ignores this folder, so it is never
committed.
