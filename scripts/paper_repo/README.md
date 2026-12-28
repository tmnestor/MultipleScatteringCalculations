# Data and code: @TITLE@

**Author:** T. M. Nestor

This deposit holds the scripts, notebooks, stored results and Python package behind the paper. It was made from commit
`@COMMIT@` of <https://github.com/tmnestor/MultipleScatteringCalculations>, where development continues.
The paper itself is not included.

Three uses, from quickest to longest:

1. **Read a number.** Every table rests on a stored result: a JSON, text or NumPy file beside the script that wrote it.
   No software is needed. The table below names them, and @RESULT_LIST@ says which script stands behind which result.
2. **Run the quick checks**, `./reproduce.sh`: scripts that compare the results with independent calculations, exact
   solutions or the stored records, and that draw the figures from the stored results. They take a few minutes, and end
   with a list of the stored files that changed.
3. **Repeat a measurement**, with the command in the table. Some take hours and many gigabytes; where that is so, the
   opening text of the script says it, with a small case to try first.

## Setting up

    conda env create -f environment.yml
    conda activate @NAME@
    python -m cubic_scattering.fortran.build

The last command compiles the Fortran kernels, once. Without it the first calculation stops and says so. To run without
a compiler, set `backend: python` under `point_kernel` in `cubic_scattering/numerics.yml`; the point kernel then runs in
NumPy, more slowly.

Run every command from the top folder of the deposit, with that folder on the Python path:

    export PYTHONPATH=.

## Checking the files

`MANIFEST.sha256` holds the SHA-256 of every file. `shasum -a 256 -c MANIFEST.sha256` checks them. A script writes its
results over the stored ones, so the same command shows afterwards which results changed. Records of running time will
always differ, and the last digits of a floating-point result may.

## Folders

| Folder | Contents |
|---|---|
| `cubic_scattering/` | The Python package: cells, coupling blocks, solvers and exact reference solutions; its tests in `tests/` |
| `scripts/` | The scripts the paper names, the scripts they import and the results they wrote |
| `Mathematica/` | Symbolic derivations and high-precision references, with their saved outputs |
| `LatexPDFs/` | The sources and data of the paper's figures |
| `scratch/` | Logs and arrays of the longer runs, where the paper has any |

## The scripts and notebooks the paper names

@TABLE@

The notebooks are plain text (`.wl`). They need Mathematica or the free Wolfram Engine; their saved outputs are here for
readers who have neither. Options in square brackets may be left out, and a name in angle brackets stands for a value.

## The tests of the package

    pytest cubic_scattering/tests -n 4 -m "not slow"

Leave out `-m "not slow"` to run them all, which takes far longer. Some tests are skipped: they compare the package with
older codes that are not included. These tests need files that belong to other work and
are not included:

@TESTS_LEFT_OUT@

## Licence

MIT, see `LICENSE`.
