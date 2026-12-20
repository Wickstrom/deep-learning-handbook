---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
style: |
  section {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 25px;
    line-height: 1.36;
    color: #0f172a;
    padding: 34px 54px 44px;
  }
  section h1 {
    font-size: 54px;
    color: #0f172a;
    margin-bottom: 12px;
  }
  section h2 {
    font-size: 38px;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 12px 0;
    padding-bottom: 6px;
    border-bottom: 3px solid #2563eb;
    display: inline-block;
  }
  section p {
    margin: 0.32em 0;
  }
  section ul, section ol {
    margin: 0.3em 0 0.3em 1.05em;
  }
  section li {
    margin: 0.24em 0;
  }
  section strong {
    color: #0f172a;
  }
  section a {
    color: #2563eb;
    text-decoration: none;
  }
  section code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.88em;
  }
  section pre {
    font-size: 0.68em;
    line-height: 1.3;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 14px;
  }
  section pre code {
    font-size: 1em;
  }
  section .katex-display {
    font-size: 1.12em;
    margin: 0.5em 0;
  }
  section blockquote {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 12px 18px;
    margin: 0.5em 0;
    border-radius: 0 8px 8px 0;
    font-size: 1.02em;
  }
  section table {
    margin: 0.45em auto;
    border-collapse: collapse;
    font-size: 1.05em;
  }
  section th, section td {
    padding: 4px 20px;
  }
  section::after {
    color: #94a3b8;
    font-size: 14px;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Practical exercises

**Convolutional neural networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 3*

---

## Implement convolution from scratch

- Implement 2D **convolution** with padding and stride in NumPy.
- Do not use PyTorch, TensorFlow, Keras or similar deep-learning frameworks.
- Input: a single-channel synthetic test image with simple shapes.
- Filters: the two $3\times3$ edge detectors from the course exercises.
- For an input image $\mathbf{X}$ and filter $\mathbf{W}$, we use the deep-learning convention for the output entries

  $$y_{i,j} = \sum_{k,m} w_{k,m}\, x^{\mathrm{pad}}_{i s + k,\; j s + m}$$

  which is technically cross-correlation. Scalars are lowercase non-bold ($x_{i,j}$, $w_{k,m}$) and arrays are uppercase bold ($\mathbf{X}$, $\mathbf{W}$).

<div class="callout">

Download the starter files with the **Download practical files** badge in the course README. The starter code has completed data loading, edge filters, checks and plotting. You fill in the convolution functions.

</div>

---

## What to implement

In `conv.py`:

- `conv2d_naive` — slide the filter over the zero-padded input with explicit loops.
- `im2col` — collect every filter patch into a column matrix of shape `(k_h * k_w, H_out * W_out)`.
- `conv2d_im2col` — convolve as a matrix multiplication between the flattened filter and the `im2col` matrix.

1. Run `uv run python check_conv.py`. Every check must pass.
2. Run `uv run python demo.py` and inspect `edges.png`.

---

## Starter files

```
03-convolutional-neural-networks-practical-files/
├── README.md
├── pyproject.toml
├── check_conv.py       # shape, reference and im2col checks
├── demo.py             # edge detection and plotting
├── data.py             # synthetic test image and edge filters
└── conv.py             # TODO: conv2d_naive, im2col, conv2d_im2col
```

The files marked `TODO` are the parts you implement. Everything else is ready to run.

---

## Set up with uv

`uv` installs Python if needed, creates the virtual environment and installs the packages in `pyproject.toml`.

1. Install `uv` once (command for macOS / Linux):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Unzip the starter files and open a terminal in the folder.
3. Sync the environment and run the checks:

   ```bash
   uv sync
   uv run python check_conv.py
   uv run python demo.py
   ```

`uv sync` creates `.venv` and installs NumPy, SciPy and Matplotlib. `uv run` executes scripts inside that environment — no manual `pip` or environment activation.

---

## Experiments

Use the options in `demo.py` to compare:

- Padding and stride: `--padding 1 --stride 1`, `--padding 0 --stride 2`
- Larger image: `--size 128` or `--size 256`

```bash
uv run python demo.py --padding 0 --stride 2 --size 128
```

- Verify the output shape with `output_size` for each setting.
- Time `conv2d_naive` and `conv2d_im2col` on a 256×256 image. Which is faster?
- Inspect `edges.png`: which filter detects horizontal edges, and which detects vertical edges?
- Optional: extend the functions to multi-channel input by summing the convolution over channels.
