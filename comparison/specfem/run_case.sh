#!/bin/bash
# Run one prepared case. Usage: run_case.sh <case folder> <SPECFEM3D folder> [bin|bin-published]
set -euo pipefail
cd "${1:?case folder}"
code=${2:?SPECFEM3D folder}/${3:-bin}
np=$(awk "/^NPROC /{print \$3}" DATA/Par_file)
# One machine: shared memory only. Open MPI would otherwise load UCX, which crashes at start-up on Graviton (libucm, Ubuntu 26.04).
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm
rm -rf OUTPUT_FILES DATABASES_MPI
mkdir -p OUTPUT_FILES DATABASES_MPI
for step in xmeshfem3D xgenerate_databases xspecfem3D; do
  start=$(date +%s.%N)
  if ! mpirun --allow-run-as-root --oversubscribe -np "$np" "$code/$step" > "OUTPUT_FILES/$step.log" 2>&1; then
    echo "$1: $step failed" >&2; tail -n 25 "OUTPUT_FILES/$step.log" >&2; exit 1
  fi
  echo "$1 $step $(echo "$(date +%s.%N) - $start" | bc) s"
done
rm -rf DATABASES_MPI OUTPUT_FILES/*.vtk
