#!/bin/bash
# Build SPECFEM3D at the pinned commit, twice: with the published plane wave (bin-published) and with plane_wave.patch (bin).
# regular_mesh.patch is in both: without it a double-precision build refuses regular meshes over rounding.
# Usage: build.sh <single|double> <folder>    Needs git, gfortran, gcc, make and Open MPI; takes a few minutes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
precision=${1:?single or double}
target=${2:?folder}
commit=3576ff837ec5a73505471dcb122a1d15b8fb05ce
if [ ! -d "$target/.git" ]; then
  git init -q "$target"
  git -C "$target" remote add origin https://github.com/SPECFEM/specfem3d.git
  git -C "$target" fetch -q --depth 1 origin $commit
  git -C "$target" checkout -q FETCH_HEAD
fi
cd "$target"
trap 'status=$?; [ $status = 0 ] || tail -n 25 configure.log make.log 2>/dev/null || true' EXIT
cp "$here/model_external_values.F90" src/generate_databases/model_external_values.F90
git apply "$here/regular_mesh.patch"
option=""
[ "$precision" = double ] && option=--enable-double-precision
./configure FC=gfortran CC=gcc MPIFC=mpif90 MPI_INC="$(mpicc --showme:incdirs | cut -d" " -f1)" --with-mpi $option > configure.log 2>&1
make -j"$(nproc)" xmeshfem3D xgenerate_databases xspecfem3D > make.log 2>&1
rm -rf bin-published && cp -r bin bin-published
git apply "$here/plane_wave.patch"
make -j"$(nproc)" xspecfem3D >> make.log 2>&1
cmp -s bin/xspecfem3D bin-published/xspecfem3D && { echo "the patch changed nothing" >&2; exit 1; }
echo "built $commit in $precision precision"
