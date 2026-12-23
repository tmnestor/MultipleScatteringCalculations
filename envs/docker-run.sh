#!/bin/bash
# Run a command in the project's Docker image, on this checkout (mounted at /work).  The image is rebuilt first,
# which is quick when nothing changed (every layer cached) and redoes only the layers whose inputs did.
#
#   envs/docker-run.sh                       a shell
#   envs/docker-run.sh python scripts/<name>.py
#
# The k-series coefficient store (numerics.yml: kseries_store) is kept between runs in the Docker volume msc-cache;
# `docker volume rm msc-cache` clears it, and the next run that needs it computes it again.
#
# MSC_IMAGE names the image (default msc); extra `docker build` arguments go in MSC_BUILD_ARGS.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
image=${MSC_IMAGE:-msc}
# shellcheck disable=SC2086  # MSC_BUILD_ARGS is split on purpose
docker build -q ${MSC_BUILD_ARGS:-} -t "$image" "$root" >/dev/null
tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-it)
# This machine's global git ignore file, read-only: the release scrub reads it (scripts/assemble_paper_repo.py), and git
# in the container then ignores what git here ignores.
ignore=()
excludes=$(git config --type=path --get core.excludesFile || true)
if [ -n "$excludes" ] && [ -f "$excludes" ]; then
    ignore=(-v "$excludes":/root/.gitignore_global:ro -e GIT_CONFIG_COUNT=1
        -e GIT_CONFIG_KEY_0=core.excludesFile -e GIT_CONFIG_VALUE_0=/root/.gitignore_global)
fi
exec docker run --rm "${tty[@]}" ${ignore[@]+"${ignore[@]}"} -v "$root":/work -v msc-cache:/root/.cache/cubic_scattering \
    "$image" "$@"
