#!/bin/bash
# Build LaTeX documents in the project's LaTeX image (envs/latex/Dockerfile): lualatex and bibtex, as often as needed.
#
#   envs/latex-run.sh LatexPDFs/<Paper>/<Paper>.tex ...           the PDF, beside its source
#   envs/latex-run.sh --out tmp LatexPDFs/<Paper>/<Paper>.tex     the PDF and the auxiliary files in the folder tmp
#
# The checkout is mounted at its own path, so that SyncTeX and the error messages name files the editor can open.
# MSC_LATEX_IMAGE names the image (default msc-latex).
set -euo pipefail
usage() { sed -n '4,5s/^# *//p' "$0" >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd -P)
image=${MSC_LATEX_IMAGE:-msc-latex}
out=()
if [ "${1:-}" = --out ]; then
    [ $# -ge 2 ] || usage
    mkdir -p "$2"
    dir=$(cd "$2" && pwd -P)
    case $dir/ in "$root"/*) ;; *) echo "--out $2: must be a folder inside $root" >&2; exit 2 ;; esac
    out=(-outdir="$dir")
    shift 2
fi
[ $# -ge 1 ] || usage
docker build -q -t "$image" "$root/envs/latex" >/dev/null
for tex in "$@"; do
    [ -f "$tex" ] || { echo "no such file: $tex" >&2; exit 2; }
    dir=$(cd "$(dirname "$tex")" && pwd -P)
    case $dir/ in "$root"/*) ;; *) echo "$tex: must be inside $root" >&2; exit 2 ;; esac
    docker run --rm -v "$root":"$root" -w "$dir" "$image" \
        latexmk -lualatex -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error \
        ${out[@]+"${out[@]}"} "$(basename "$tex")"
done
