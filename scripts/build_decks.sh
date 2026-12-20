#!/usr/bin/env bash
#
# Build the Markdown/Marp decks and export the interactive Marimo demos.
#
#   ./scripts/build_decks.sh
#   python3 -m http.server --directory build 8000
#
# The build is staged and replaces build/ only after all checks succeed.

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
    "$STAGE/01/intro/assets" \
    "$STAGE/02/neural-networks/assets" \
    "$STAGE/02/neural-networks/demos" \
    "$STAGE/03/cnn/demos"

pack_zip() {
    "$UV" run python - "$1" "$2" <<'PY'
import sys
import zipfile
from pathlib import Path

source = Path(sys.argv[1])
output = Path(sys.argv[2])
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
}

echo "→ Lecture 1: Introduction (Marp + exercises)"
cp -R slides/assets/01 "$STAGE/01/intro/assets/01"
"$MARP" --html --allow-local-files \
    --output "$STAGE/01/intro/index.html" slides/01-intro.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/01/intro/exercises-understanding.html" \
    exercises/01-intro-understanding.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/01/intro/exercises-practical.html" \
    exercises/01-intro-practical.md
pack_zip exercises/01-intro-practical-files \
    "$STAGE/01/intro/exercises-practical-files.zip"

echo "→ Lecture 2: Neural Networks (Marp + Marimo demos + exercises)"
"$UV" run marimo export html-wasm notebooks/02/neuron_demo.py \
    -o "$STAGE/02/neural-networks/demos/neuron" --mode run --no-show-code
"$UV" run marimo export html-wasm notebooks/02/stacking_demo.py \
    -o "$STAGE/02/neural-networks/demos/stacking" --mode run --no-show-code
cp -R slides/assets/02 "$STAGE/02/neural-networks/assets/02"
"$MARP" --html --allow-local-files \
    --output "$STAGE/02/neural-networks/index.html" slides/02-neural-networks.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/02/neural-networks/exercises-understanding.html" \
    exercises/02-neural-networks-understanding.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/02/neural-networks/exercises-practical.html" \
    exercises/02-neural-networks-practical.md
pack_zip exercises/02-neural-networks-practical-files \
    "$STAGE/02/neural-networks/exercises-practical-files.zip"
pack_zip exercises/02-neural-networks-logreg-files \
    "$STAGE/02/neural-networks/exercises-practical-logreg-files.zip"

echo "→ Lecture 3: Convolutional Neural Networks (Marp + Marimo demos + exercises)"
"$UV" run marimo export html-wasm notebooks/03/convolution_demo.py \
    -o "$STAGE/03/cnn/demos/convolution" --mode run --no-show-code
"$UV" run marimo export html-wasm notebooks/03/stride_padding_demo.py \
    -o "$STAGE/03/cnn/demos/stride_padding" --mode run --no-show-code
"$MARP" --html --allow-local-files \
    --output "$STAGE/03/cnn/index.html" slides/03-convolutional-neural-networks.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/03/cnn/exercises-understanding.html" \
    exercises/03-convolutional-neural-networks-understanding.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/03/cnn/exercises-practical.html" \
    exercises/03-convolutional-neural-networks-practical.md
pack_zip exercises/03-convolutional-neural-networks-practical-files \
    "$STAGE/03/cnn/exercises-practical-files.zip"

cp index.html "$STAGE/index.html"
find "$STAGE" -name 'CLAUDE.md' -delete

echo "→ Checking iframe and image targets"
"$UV" run python - "$STAGE" <<'PY'
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(sys.argv[1]).resolve()
repo = root.parent
decks = [
    root / "01/intro/index.html",
    root / "01/intro/exercises-understanding.html",
    root / "01/intro/exercises-practical.html",
    root / "02/neural-networks/index.html",
    root / "02/neural-networks/exercises-understanding.html",
    root / "02/neural-networks/exercises-practical.html",
    root / "03/cnn/index.html",
    root / "03/cnn/exercises-understanding.html",
    root / "03/cnn/exercises-practical.html",
]
sources = sorted((repo / "slides").glob("*.md"))
sources += sorted((repo / "exercises").glob("*.md"))
pattern = re.compile(
    r"<(?:iframe|img)\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)

missing: list[str] = []
checked = 0

def check(text: str, base: Path, label: str, skip_demos: bool = False) -> None:
    global checked
    for src in pattern.findall(text):
        if src.startswith(("data:", "http://", "https://", "//", "#")):
            continue
        target_path = unquote(urlsplit(src).path)
        if not target_path or (skip_demos and target_path.startswith("demos/")):
            continue
        checked += 1
        if not (base / target_path).resolve().exists():
            missing.append(f"{label} -> {src}")

for deck in decks:
    if not deck.exists():
        missing.append(f"missing deck: {deck.relative_to(root)}")
        continue
    check(deck.read_text(encoding="utf-8", errors="ignore"), deck.parent,
          str(deck.relative_to(root)))

for source in sources:
    check(source.read_text(encoding="utf-8", errors="ignore"), source.parent,
          str(source.relative_to(repo)), skip_demos=True)

if missing:
    print("error: broken iframe/image targets:", file=sys.stderr)
    for item in missing:
        print(f"  {item}", file=sys.stderr)
    sys.exit(1)
print(f"✓ checked {checked} iframe/image targets")
PY

touch "$STAGE/.nojekyll"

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
