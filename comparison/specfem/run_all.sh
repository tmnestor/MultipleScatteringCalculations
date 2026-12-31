#!/bin/bash
# Build SPECFEM3D, run every case of cases.yml and compare with the exact solutions where there are any; one command for a rented machine.
# Usage, from the repository root, as root in Debian or Ubuntu: comparison/specfem/run_all.sh <record name> [regular expression that picks the runs, such as ^(layers|body)]
# Writes comparison/specfem/<record name>.json and the seismograms under comparison/specfem/runs.
set -euo pipefail
record=${1:?record name}
only=${2:-.}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
code=/opt/specfem3d
if [ ! -x $code/bin/xspecfem3D ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update > /dev/null
  apt-get install -y --no-install-recommends git ca-certificates gfortran gcc g++ make libopenmpi-dev openmpi-bin bc gawk > /dev/null
  bash "$here/build.sh" double $code
fi
echo "$(uname -m), $(nproc) processors, ${MSC_HOST:-unnamed machine}"
cd "$root"
failed=0
while read -r run; do
  [[ "$run" =~ $only ]] || continue
  bash "$here/run_case.sh" "$here/runs/$run" $code bin < /dev/null || { failed=1; break; }
done < <(python "$here/make_case.py")
if compgen -G "$here/runs/flat-*/OUTPUT_FILES/*.semd" > /dev/null || compgen -G "$here/runs/sphere*/OUTPUT_FILES/*.semd" > /dev/null; then
  PYTHONPATH="$root:$root/scripts" python "$here/check_exact.py" "$record"
fi
exit $failed
