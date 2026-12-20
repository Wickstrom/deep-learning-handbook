# Lecture 3 practical exercise — convolution from scratch

Implement 2D convolution with padding and stride in NumPy: first with explicit
loops, then as matrix multiplication with `im2col`. The starter code contains
the test image, the edge filters, the checks and the plotting. You fill in the
three functions marked `TODO` in `conv.py`.

## Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/), which installs Python if needed, creates the
  virtual environment and installs the packages listed in `pyproject.toml`.

Install uv once:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Set up and run

Unzip the starter files, open a terminal in this folder, and run:

```bash
uv sync
uv run python check_conv.py
uv run python demo.py
```

- `uv sync` creates a local `.venv` and installs NumPy, SciPy and Matplotlib
  from `pyproject.toml`.
- `uv run python ...` runs a script inside that environment. You do not need to
  activate the environment or use `pip` manually.
- `check_conv.py` compares your convolution with a SciPy reference and checks
  shapes, padding, stride and the `im2col` layout.
- `demo.py` applies the two edge filters to a synthetic image and saves
  `edges.png`.

## What to implement

Look for the blocks marked `REPLACE NEXT PART WITH YOUR SOLUTION` in `conv.py`:

1. `conv2d_naive` — slide the filter over the zero-padded input with explicit
   loops. Use the already implemented `output_size` for the output shape.
2. `im2col` — collect every filter patch into a column matrix of shape
   `(k_h * k_w, H_out * W_out)`.
3. `conv2d_im2col` — convolve by multiplying the flattened filter with the
   `im2col` matrix and reshaping the result.

We use the deep-learning convention

```text
y[i, j] = sum_{k, m} w[k, m] * x_pad[i * stride + k, j * stride + m]
```

which is technically cross-correlation. Do not use PyTorch, TensorFlow, Keras
or similar deep-learning frameworks. NumPy, SciPy (for the checks) and
Matplotlib (for plotting) are allowed.

## Experiments

- Change `--padding` and `--stride` in `demo.py` and verify the output shape
  with `output_size`: `uv run python demo.py --padding 0 --stride 2`.
- Compare `conv2d_naive` and `conv2d_im2col` by runtime on a 256×256 image.
- Inspect `edges.png`: which filter detects horizontal edges, and which detects
  vertical edges?
- Optional: extend the functions to multi-channel input by summing the
  convolution over channels.
