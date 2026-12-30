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
    "$STAGE/03/cnn/demos" \
    "$STAGE/04/architectures" \
    "$STAGE/05/visualization" \
    "$STAGE/06/rnn" \
    "$STAGE/07/rnn-gated" \
    "$STAGE/08/attention" \
    "$STAGE/09/autoencoders" \
    "$STAGE/10/vae" \
    "$STAGE/11/gans" \
    "$STAGE/12/special-topics" \
    "$STAGE/13/initialization" \
    "$STAGE/14/transfer-learning" \
    "$STAGE/15/repetition"

pack_zip() {
    local output="$1"
    shift
    "$UV" run python - "$output" "$@" <<'PY'
import sys
import zipfile
from pathlib import Path

output = Path(sys.argv[1])
sources = [Path(path) for path in sys.argv[2:]]
with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
    for source in sources:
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
cp -R exercises/assets/01/. "$STAGE/01/intro/assets/01/"
"$MARP" --html --allow-local-files \
    --output "$STAGE/01/intro/index.html" slides/01-intro.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/01/intro/exercises-understanding.html" \
    exercises/01-intro-understanding.md
"$MARP" --html --allow-local-files \
    --output "$STAGE/01/intro/exercises-practical.html" \
    exercises/01-intro-practical.md
pack_zip "$STAGE/01/intro/exercises-practical-files.zip" \
    exercises/01-intro-practical-files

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
pack_zip "$STAGE/02/neural-networks/exercises-practical-files.zip" \
    exercises/02-neural-networks-practical-files \
    exercises/02-neural-networks-logreg-files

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
pack_zip "$STAGE/03/cnn/exercises-practical-files.zip" \
    exercises/03-convolutional-neural-networks-practical-files

build_scaffold_deck() {
    local dir="$1"
    local label="$2"
    local slides="$3"
    local understanding="$4"
    local practical="$5"
    echo "→ $label (Marp)"
    "$MARP" --html --allow-local-files \
        --output "$STAGE/$dir/index.html" "$slides"
    "$MARP" --html --allow-local-files \
        --output "$STAGE/$dir/exercises-understanding.html" "$understanding"
    "$MARP" --html --allow-local-files \
        --output "$STAGE/$dir/exercises-practical.html" "$practical"
}

build_scaffold_deck 04/architectures "Lecture 4: Architectures, Segmentation and Detection" \
    slides/04-architectures-segmentation-detection.md \
    exercises/04-architectures-segmentation-detection-understanding.md \
    exercises/04-architectures-segmentation-detection-practical.md
mkdir -p "$STAGE/05/visualization/assets/05"
cp -R exercises/assets/05/. "$STAGE/05/visualization/assets/05/"
build_scaffold_deck 05/visualization "Lecture 5: Visualization and Uncertainty" \
    slides/05-visualization-and-uncertainty.md \
    exercises/05-visualization-and-uncertainty-understanding.md \
    exercises/05-visualization-and-uncertainty-practical.md
mkdir -p "$STAGE/06/rnn/assets/06"
cp -R slides/assets/06/. "$STAGE/06/rnn/assets/06/"
build_scaffold_deck 06/rnn "Lecture 6: Recurrent Neural Networks, LSTM and GRU" \
    slides/06-recurrent-neural-networks-intro.md \
    exercises/06-recurrent-neural-networks-intro-understanding.md \
    exercises/06-recurrent-neural-networks-intro-practical.md
mkdir -p "$STAGE/07/rnn-gated/assets/07"
cp -R slides/assets/07/. "$STAGE/07/rnn-gated/assets/07/"
build_scaffold_deck 07/rnn-gated "Lecture 7: Attention and Transformers" \
    slides/07-recurrent-neural-networks-gated-recurrent-units-long-short-term-memory.md \
    exercises/07-recurrent-neural-networks-gated-recurrent-units-long-short-term-memory-understanding.md \
    exercises/07-recurrent-neural-networks-gated-recurrent-units-long-short-term-memory-practical.md
mkdir -p "$STAGE/08/attention/assets/08"
cp -R slides/assets/08/. "$STAGE/08/attention/assets/08/"
build_scaffold_deck 08/attention "Lecture 8: Transformers and Beyond" \
    slides/08-attention-and-application-vision.md \
    exercises/08-attention-and-application-vision-understanding.md \
    exercises/08-attention-and-application-vision-practical.md
build_scaffold_deck 09/autoencoders "Lecture 9: Autoencoders" \
    slides/09-autoencoders.md \
    exercises/09-autoencoders-understanding.md \
    exercises/09-autoencoders-practical.md
build_scaffold_deck 10/vae "Lecture 10: Variational Autoencoders" \
    slides/10-variational-autoencoders.md \
    exercises/10-variational-autoencoders-understanding.md \
    exercises/10-variational-autoencoders-practical.md
build_scaffold_deck 11/gans "Lecture 11: Generative Adversarial Networks" \
    slides/11-generative-adversarial-networks.md \
    exercises/11-generative-adversarial-networks-understanding.md \
    exercises/11-generative-adversarial-networks-practical.md
build_scaffold_deck 12/special-topics "Lecture 12: Special Topics" \
    slides/12-special-topics.md \
    exercises/12-special-topics-understanding.md \
    exercises/12-special-topics-practical.md
build_scaffold_deck 13/initialization "Lecture 13: Initialization, Dropout, Batch Normalization and Data Augmentation" \
    slides/13-initialization-dropout-batch-normalization-data-augmentation.md \
    exercises/13-initialization-dropout-batch-normalization-data-augmentation-understanding.md \
    exercises/13-initialization-dropout-batch-normalization-data-augmentation-practical.md
mkdir -p "$STAGE/14/transfer-learning/assets/14"
cp -R slides/assets/14/. "$STAGE/14/transfer-learning/assets/14/"
build_scaffold_deck 14/transfer-learning "Lecture 14: Transfer Learning and Loss Surface" \
    slides/14-transfer-learning-and-loss-surface.md \
    exercises/14-transfer-learning-and-loss-surface-understanding.md \
    exercises/14-transfer-learning-and-loss-surface-practical.md
build_scaffold_deck 15/repetition "Lecture 15: Repetition" \
    slides/15-repetition.md \
    exercises/15-repetition-understanding.md \
    exercises/15-repetition-practical.md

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
    root / "04/architectures/index.html",
    root / "04/architectures/exercises-understanding.html",
    root / "04/architectures/exercises-practical.html",
    root / "05/visualization/index.html",
    root / "05/visualization/exercises-understanding.html",
    root / "05/visualization/exercises-practical.html",
    root / "06/rnn/index.html",
    root / "06/rnn/exercises-understanding.html",
    root / "06/rnn/exercises-practical.html",
    root / "07/rnn-gated/index.html",
    root / "07/rnn-gated/exercises-understanding.html",
    root / "07/rnn-gated/exercises-practical.html",
    root / "08/attention/index.html",
    root / "08/attention/exercises-understanding.html",
    root / "08/attention/exercises-practical.html",
    root / "09/autoencoders/index.html",
    root / "09/autoencoders/exercises-understanding.html",
    root / "09/autoencoders/exercises-practical.html",
    root / "10/vae/index.html",
    root / "10/vae/exercises-understanding.html",
    root / "10/vae/exercises-practical.html",
    root / "11/gans/index.html",
    root / "11/gans/exercises-understanding.html",
    root / "11/gans/exercises-practical.html",
    root / "12/special-topics/index.html",
    root / "12/special-topics/exercises-understanding.html",
    root / "12/special-topics/exercises-practical.html",
    root / "13/initialization/index.html",
    root / "13/initialization/exercises-understanding.html",
    root / "13/initialization/exercises-practical.html",
    root / "14/transfer-learning/index.html",
    root / "14/transfer-learning/exercises-understanding.html",
    root / "14/transfer-learning/exercises-practical.html",
    root / "15/repetition/index.html",
    root / "15/repetition/exercises-understanding.html",
    root / "15/repetition/exercises-practical.html",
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
