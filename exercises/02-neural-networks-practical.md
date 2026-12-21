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

**Neural networks and backpropagation**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 2*

---

## Exercise 1 — Build a multilayer perceptron from scratch

- Implement and train a small **multilayer perceptron** in NumPy.
- Do not use PyTorch, TensorFlow, Keras or similar deep-learning frameworks.
- Dataset: **two moons** from `scikit-learn`, with 1000 training and 1000 test samples. Try **two circles** as an optional extra.
- Architecture: 2 inputs → two hidden layers → 2 output neurons with **softmax**.
- Loss: **cross-entropy**.

<div class="callout">

Download the starter files with the **Download practical files** badge in the course README. The starter code has completed data loading, training and plotting. You fill in the layers and the loss.

</div>

---

## Exercise 1 — What to implement

In `mlp/layers.py`:

- `Dense.forward` — compute the layer output `x W + b`.
- `Dense.backward` — compute the gradients `dw`, `db` and `dx`.
- `ReLU.forward` and `ReLU.backward`.
- `Tanh.forward` and `Tanh.backward`.

In `mlp/losses.py`:

- `softmax` — a numerically stable softmax for each row.
- `softmax_cross_entropy` — the mean cross-entropy loss and its gradient with respect to the logits.

1. Run `uv run python gradient_check.py`. Every relative error must be below `1e-6`.
2. Run `uv run python train.py` and inspect `decision_boundary.png`.

---

## Exercise 2 — Logistic regression: write the loops

A **logistic regression** model is already implemented for you: one sigmoid output with **mean squared error** (the same pieces as the Lecture 1 practical), gradients, the update step, data loading and plotting are all complete.

**Your task:** implement only the two loops in `train.py`:

- `train_and_evaluate(...)` — the **training loop**: shuffle the samples, split into mini-batches, and run gradient descent for every epoch.
- `evaluate(model, x, y)` — the **evaluation loop**: mean loss and accuracy on a dataset.

Download the starter files with the **Download practical files** badge in the course README. The zip contains both the Exercise 1 and Exercise 2 folders. Then run:

```bash
uv run python train.py
```

---

## Starter files

```
02-neural-networks-practical-files/      # Exercise 1
├── README.md
├── pyproject.toml
├── gradient_check.py   # finite-difference gradient checks
├── train.py            # training options and plotting
└── mlp/
    ├── data.py         # two moons / two circles
    ├── layers.py       # TODO: Dense, ReLU, Tanh
    ├── losses.py       # TODO: softmax and cross-entropy
    └── network.py      # complete MLP and training loop

02-neural-networks-logreg-files/         # Exercise 2
├── README.md
├── pyproject.toml
├── train.py            # TODO: training and evaluation loops
├── model.py            # complete logistic regression model
└── data.py             # two moons / two circles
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
   uv run python gradient_check.py   # Exercise 1 only
   uv run python train.py
   ```

`uv sync` creates `.venv` and installs NumPy, scikit-learn and Matplotlib. `uv run` executes scripts inside that environment — no manual `pip` or environment activation.

---

## Exercise 1 — Experiments

Use the options in `train.py` to compare:

- Activation function: `--activation relu` or `--activation tanh`
- Weight initialization: `--init he` or `--init xavier`
- Learning rate: `--lr 0.01`, `--lr 0.1` or `--lr 1.0`
- Hidden units: `--hidden 4 4`, `--hidden 16 16` or `--hidden 64 64`
- Optional dataset: `--dataset circles`

```bash
uv run python train.py --activation tanh --lr 0.05 --hidden 32 32 --dataset moons
```

Report the final test accuracy and explain how each change affects training and generalization.

---

## Exercise 2 — Run and report

- Try different learning rates (`--lr 0.1`, `--lr 0.5`, `--lr 2.0`) and batch sizes (`--batch-size 16`, `--batch-size 128`).
- Inspect `decision_boundary.png`: the boundary of a logistic regression model is a **straight line**. Why?
- Compare the final test accuracy with Exercise 1. What does the MLP gain from its hidden layers?
