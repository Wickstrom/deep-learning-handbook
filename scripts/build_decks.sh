#!/usr/bin/env bash
#
# Export the lecture decks:
#   - Lecture 1 is a Marimo notebook exported to WebAssembly.
#   - Lectures 2 and 3 are Marp Markdown decks. Their interactive demos are
#     Marimo notebooks exported to WebAssembly and embedded with iframes.
#
#   ./scripts/build_decks.sh
#   python3 -m http.server --directory build 8000
#
# The build is staged in a temporary directory and replaces build/ only after
# every export and the iframe/image target check succeed.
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
STAGE="$(mktemp -d "$PWD/.build-stage.XXXXXX")"
cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT

mkdir -p \
    "$STAGE/00" \
    "$STAGE/02/neural-networks/assets" \
    "$STAGE/02/neural-networks/demos" \
    "$STAGE/03/cnn/demos"

echo "→ Lecture 1: Introduction (Marimo)"
"$UV" run marimo export html-wasm notebooks/00/intro.py \
    -o "$STAGE/00/intro" --mode run --no-show-code
# marimo exports its own assets but not the notebook's media directory, so the
# figures have to sit next to the generated index.html.
cp -R notebooks/00/media "$STAGE/00/intro/"

echo "→ Lecture 2: Neural Networks (Marp + Marimo demos)"
"$UV" run marimo export html-wasm notebooks/02/neuron_demo.py \
    -o "$STAGE/02/neural-networks/demos/neuron" --mode run --no-show-code
"$UV" run marimo export html-wasm notebooks/02/stacking_demo.py \
    -o "$STAGE/02/neural-networks/demos/stacking" --mode run --no-show-code
# Keep the generated SVG figures next to the deck for local-file references.
cp -R slides/assets/02 "$STAGE/02/neural-networks/assets/02"
"$MARP" --html --allow-local-files \
    --output "$STAGE/02/neural-networks/index.html" slides/02-neural-networks.md

echo "→ Lecture 2 exercises (Marp + starter files)"
"$MARP" --html --allow-local-files \
    --output "$STAGE/02/neural-networks/exercises-understanding.html" \
    exercises/02-neural-networks-understanding.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/02/neural-networks/exercises-practical.html" \
    exercises/02-neural-networks-practical.md
"$UV" run python - "$STAGE/02/neural-networks/exercises-practical-files.zip" <<'PY'
import sys
import zipfile
from pathlib import Path

source = Path("exercises/02-neural-networks-practical-files")
output = Path(sys.argv[1])
with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if any(part in {"__pycache__", ".venv"} or part.startswith(".") for part in relative.parts):
            continue
        if path.suffix == ".pyc":
            continue
        archive.write(path, Path(source.name) / relative)
PY

echo "→ Lecture 3: Convolutional Neural Networks (Marp + Marimo demos)"
"$UV" run marimo export html-wasm notebooks/03/convolution_demo.py \
    -o "$STAGE/03/cnn/demos/convolution" --mode run --no-show-code
"$UV" run marimo export html-wasm notebooks/03/stride_padding_demo.py \
    -o "$STAGE/03/cnn/demos/stride_padding" --mode run --no-show-code
"$MARP" --html --allow-local-files \
    --output "$STAGE/03/cnn/index.html" slides/03-convolutional-neural-networks.md

cp index.html "$STAGE/index.html"

# marimo drops a CLAUDE.md next to each export; it is not part of the site.
find "$STAGE" -name 'CLAUDE.md' -delete

echo "→ Checking iframe and image targets"
"$UV" run python - "$STAGE" <<'PY'
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(sys.argv[1]).resolve()
decks = [
    root / "02/neural-networks/index.html",
    root / "03/cnn/index.html",
]
pattern = re.compile(
    r"<(?:iframe|img)\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)

missing: list[str] = []
checked = 0
for deck in decks:
    if not deck.exists():
        missing.append(f"missing deck: {deck.relative_to(root)}")
        continue
    text = deck.read_text(encoding="utf-8", errors="ignore")
    for src in pattern.findall(text):
        if src.startswith(("data:", "http://", "https://", "//", "#")):
            continue
        target_path = unquote(urlsplit(src).path)
        if not target_path:
            continue
        target = (deck.parent / target_path).resolve()
        checked += 1
        if not target.exists():
            missing.append(f"{deck.relative_to(root)} -> {src}")

# Marp may inline local images, so also check the Lecture 2 source references.
source = (root.parent / "slides/02-neural-networks.md").resolve()
if not source.exists():
    missing.append("missing source: slides/02-neural-networks.md")
else:
    for src in pattern.findall(source.read_text(encoding="utf-8")):
        if src.startswith(("data:", "http://", "https://", "//", "#")):
            continue
        target_path = unquote(urlsplit(src).path)
        if not target_path or target_path.startswith("demos/"):
            continue
        checked += 1
        if not (source.parent / target_path).resolve().exists():
            missing.append(f"slides/02-neural-networks.md -> {src}")

if missing:
    print("error: broken iframe/image targets:", file=sys.stderr)
    for item in missing:
        print(f"  {item}", file=sys.stderr)
    sys.exit(1)
print(f"✓ checked {checked} iframe/image targets")
PY

# GitHub Pages must not run the site through Jekyll.
touch "$STAGE/.nojekyll"

# Replace build/ only after all steps succeeded.
rm -rf "$OUT.prev"
if [ -d "$OUT" ]; then
    mv "$OUT" "$OUT.prev"
fi
mv "$STAGE" "$OUT"
rm -rf "$OUT.prev"
trap - EXIT

echo
echo "Decks written to $OUT/."
echo "Serve them with:  python3 -m http.server --directory $OUT 8000"
