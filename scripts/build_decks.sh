#!/usr/bin/env bash
#
# Export the lecture decks:
#   - Lectures 1 and 2 are Marimo notebooks exported to WebAssembly.
#   - Lecture 3 is a Marp Markdown deck; its interactive convolution demo is
#     a Marimo notebook exported to WebAssembly and embedded with an iframe.
#
#   ./scripts/build_decks.sh
#   python3 -m http.server --directory build 8000
#
# The script uses the Python environment created by `uv sync` and the Node
# dependencies pinned in package-lock.json (`npm ci`, run automatically on the
# first build).

set -euo pipefail

cd "$(dirname "$0")/.."

UV="${UV:-uv}"
if ! command -v "$UV" >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        UV="$HOME/.local/bin/uv"
    else
        echo "error: uv not found. Install it from https://docs.astral.sh/uv/" >&2
        exit 1
    fi
fi

MARP="node_modules/.bin/marp"
if [ ! -x "$MARP" ]; then
    if ! command -v npm >/dev/null 2>&1; then
        echo "error: npm not found. Install Node.js from https://nodejs.org/" >&2
        exit 1
    fi
    echo "→ Installing Node dependencies"
    npm ci
fi

OUT="build"

rm -rf "$OUT"
mkdir -p "$OUT/00" "$OUT/01" "$OUT/03/cnn/demos"

echo "→ Lecture 1: Introduction"
"$UV" run marimo export html-wasm notebooks/00/intro.py \
    -o "$OUT/00/intro" --mode run --no-show-code
# marimo exports its own assets but not the notebook's media directory, so the
# figures have to sit next to the generated index.html.
cp -R notebooks/00/media "$OUT/00/intro/"

echo "→ Lecture 2: Neural networks"
"$UV" run marimo export html-wasm notebooks/01/neural_networks.py \
    -o "$OUT/01/neural_networks" --mode run --no-show-code

echo "→ Lecture 3: Convolutional Neural Networks (Marp)"
"$UV" run marimo export html-wasm notebooks/03/convolution_demo.py \
    -o "$OUT/03/cnn/demos/convolution" --mode run --no-show-code
"$UV" run marimo export html-wasm notebooks/03/stride_padding_demo.py \
    -o "$OUT/03/cnn/demos/stride_padding" --mode run --no-show-code
"$MARP" --html --allow-local-files \
    --output "$OUT/03/cnn/index.html" slides/03-cnn.md

cp index.html "$OUT/index.html"

# marimo drops a CLAUDE.md next to each export; it is not part of the site.
find "$OUT" -name 'CLAUDE.md' -delete

# GitHub Pages must not run the site through Jekyll.
touch "$OUT/.nojekyll"

echo
echo "Decks written to $OUT/."
echo "Serve them with:  python3 -m http.server --directory $OUT 8000"
