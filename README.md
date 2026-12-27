# MultipleScatteringCalculations

Elastic multiple scattering from cubic heterogeneities by the T-matrix method. The medium is divided
into cubes; each cube scatters through a single-site T-matrix `T₀`, the cubes are coupled by the
inter-site Green's tensor `G₀`, and the Foldy–Lax system `T = T₀ (I − G₀ T₀)⁻¹` carries the multiple
scattering. The work originates in T. M. Nestor's PhD thesis (Australian National University, 1996).

The principal product is the mathematics, written up in LaTeX. The Python and Wolfram Language code
exist to validate it: every result in the documents is checked by two independent implementations,
one symbolic and one numerical.

## The papers

| | |
|---|---|
| The singular integrals of polynomial cubes: one cell, and cells coupled to each other | `LatexPDFs/ExactCouplingIntegrals/PolynomialCubeIntegrals.pdf`, with `Supplement.pdf` beside it |
| The error of polynomial voxels: the law on a layer, and in three dimensions | `LatexPDFs/PolynomialVoxelError/PolynomialVoxelError.pdf`, with `Supplement.pdf` beside it |
| Coupling integrals at a welded elastic interface | `LatexPDFs/InterfaceCouplingIntegrals/InterfaceCouplingIntegrals.pdf` |
| Single-site T-matrix of a Legendre cell, and coupling integrals of polynomial cubes (archived, merged into the paper on the integrals) | `LatexPDFs/archive/LegendreCellTMatrix/LegendreCellTMatrix.pdf`, `LatexPDFs/archive/ExactCouplingIntegrals/ExactCouplingIntegrals.pdf` |
| Octree refinement (archived, not a paper) | `LatexPDFs/archive/OctreeRefinementArchive/OctreeRefinementArchive.pdf` |
| Cartesian multipole hierarchy, superseded by the Legendre expansion (archived, not a paper) | `LatexPDFs/archive/CartesianMultipoleHierarchyArchive/CartesianMultipoleHierarchyArchive.pdf` |
| Earlier combined version, as submitted to JCP | `LatexPDFs/archive/CartesianMultipoleHierarchyArchive/JCP/ContinuumLimit_JCP.pdf` |
| Notebooks | `Mathematica/ContinuumLimit_*.wl` |
| Python cross-checks | `scripts/crosscheck_*.py` and the pilots and gates named in the paper |

The last section of the Error paper's supplement lists which notebook and script produce each result.

## Repository layout

| Folder | Contents |
|---|---|
| `cubic_scattering/` | The Python package: single-site T-matrices, inter-site propagators, Foldy–Lax solvers, reference solutions. Tests in `cubic_scattering/tests/`. |
| `Mathematica/` | Symbolic derivations and high-precision references (`.wl` scripts and notebooks). `TakeuchiSaito.wl` is a self-contained library for the radial equations of a spherically stratified elastic body; run `TSSelfTest[]` after loading it. |
| `scripts/` | Measurement scripts. `gate_*.py` are pass/fail checks, `crosscheck_*.py` compare against the notebooks, `pilot_*.py` are exploratory measurements. |
| `LatexPDFs/`, `docs/`, `paper/` | LaTeX documents and their PDFs. |
| `FFTProp.py/` | A Python port of the thesis Fortran, including the directional sweeps. |
| `PhD_fortran_code/` | The thesis Fortran and related reference code. |

Documents can lag the code. Where a document and a validated script disagree, trust the script.

## Setup

```bash
conda env create -f envs/seismic.yml
conda activate seismic
```

To run on AWS (EC2 runners, or AWS Batch for sweeps) from this checkout without committing, see
`aws/README.md`.

## Running

```bash
# Package tests (the full suite is slow; run a single file first)
conda run -n seismic python -m pytest cubic_scattering/tests/ -v

# A gate or cross-check
conda run -n seismic python scripts/<name>.py

# A Wolfram Language script
wolframscript -file Mathematica/<name>.wl

# LaTeX: the article needs lualatex (fontspec); run twice, with bibtex where a .bib is used
cd LatexPDFs/<Paper> && lualatex <Paper>.tex   # e.g. PolynomialVoxelError

# The same in Docker, with the pinned TeX Live and fonts of envs/latex/Dockerfile; runs bibtex and repeats as needed
envs/latex-run.sh LatexPDFs/<Paper>/<Paper>.tex
```

## Conventions

- Coordinates: z is axis 0 (down), x is axis 1, y is axis 2; right-handed.
- Time dependence `e^{−iωt}`; scattered waves are outgoing `e^{+ikr}`.

## Citation

Citation metadata is in `CITATION.cff`.

## License

MIT; see `LICENSE`.

## References

- T. M. Nestor (1996). *Seismic Wave Propagation in Heterogeneous Media: Summing the Multiple
  Scattering Series.* PhD thesis, Australian National University.
- B. L. N. Kennett (1983). *Seismic Wave Propagation in Stratified Media.* Cambridge University Press.
- H. Takeuchi and M. Saito (1972). Seismic surface waves. In *Methods in Computational Physics* 11,
  217–295. Academic Press.
