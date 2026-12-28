#!/usr/bin/env bash
# The quick checks. Run from the top folder of the deposit, inside the conda environment, after
#   python -m cubic_scattering.fortran.build
# Each check exits non-zero if it fails, which stops the run. The longer measurements are listed in README.md.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.
start=$(date +%s)
run() { echo; echo "== $*"; python -u "$@"; }

@QUICK@

echo; echo "all quick checks ran to the end in $(( $(date +%s) - start )) s"
echo "Files written again that are not the same byte for byte. Drawings, running times and last digits differ from one"
echo "machine to another; see README.md, Checking the files:"
{ shasum -a 256 -c MANIFEST.sha256 2>/dev/null || true; } | sed -n 's/: FAILED$//p'
