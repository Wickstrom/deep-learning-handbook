#!/usr/bin/env bash
#
# Export draw.io figure sources to SVG assets for the slide decks.
#
#   ./scripts/export_figures.sh              # export all figures
#   ./scripts/export_figures.sh 06           # export Lecture 06 figures
#   ./scripts/export_figures.sh 06/rnn_unrolled.drawio
#
# Sources: figures/<lecture>/<name>.drawio
# Output:  slides/assets/<lecture>/<name>.svg

set -euo pipefail

cd "$(dirname "$0")/.."

DRAWIO="${DRAWIO:-/Applications/draw.io.app/Contents/MacOS/draw.io}"
if [ ! -x "$DRAWIO" ]; then
    DRAWIO="$(command -v drawio || true)"
fi
if [ -z "$DRAWIO" ] || [ ! -x "$DRAWIO" ]; then
    echo "error: draw.io CLI not found. Set DRAWIO=/path/to/drawio." >&2
    exit 1
fi

if [ "$#" -gt 0 ]; then
    targets=()
    for arg in "$@"; do
        if [ -d "figures/$arg" ]; then
            while IFS= read -r -d '' file; do targets+=("$file"); done \
                < <(find "figures/$arg" -name '*.drawio' -type f -print0 | sort -z)
        elif [ -f "figures/$arg" ]; then
            targets+=("figures/$arg")
        else
            echo "error: no draw.io figures match '$arg'" >&2
            exit 1
        fi
    done
else
    targets=()
    while IFS= read -r -d '' file; do targets+=("$file"); done \
        < <(find figures -name '*.drawio' -type f -print0 | sort -z)
fi

if [ "${#targets[@]}" -eq 0 ]; then
    echo "No draw.io figures found under figures/."
    exit 0
fi

for source in "${targets[@]}"; do
    source="${source#./}"
    relative="${source#figures/}"
    lecture="${relative%%/*}"
    name="$(basename "$relative" .drawio)"
    output_dir="slides/assets/$lecture"
    output="$output_dir/$name.svg"
    mkdir -p "$output_dir"
    echo "→ $source -> $output"
    "$DRAWIO" --export --format svg --theme light \
        --output "$output" "$source" >/dev/null 2>&1
done
