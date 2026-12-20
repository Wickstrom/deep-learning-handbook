# Lecture 2 practical exercise — multilayer perceptron

Build and train a small multilayer perceptron from scratch with NumPy. The
starter code contains the data loading, network structure, training loop and
plotting. You fill in the missing parts of the layers and the loss.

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

See the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)
for other options.

## Set up and run

Unzip the starter files, open a terminal in this folder, and run:

```bash
uv sync
uv run python gradient_check.py
uv run python train.py
```

- `uv sync` creates a local `.venv` and installs NumPy, scikit-learn and
  Matplotlib from `pyproject.toml`.
- `uv run python ...` runs a script inside that environment. You do not need to
  activate the environment or use `pip` manually.
- `gradient_check.py` compares your analytic gradients with finite differences.
  Fix the `TODO` sections until every relative error is below `1e-6`.
- `train.py` trains on two moons and saves `decision_boundary.png`.

If you add a package, use `uv add <package>`; uv updates `pyproject.toml` and
the lock file.

## Files

```
02-neural-networks-practical-files/
├── README.md
├── pyproject.toml
├── gradient_check.py   # finite-difference gradient checks
├── train.py            # data, training options and plotting
└── mlp/
    ├── data.py         # two moons / two circles from scikit-learn
    ├── layers.py       # TODO: Dense, ReLU and Tanh
    ├── losses.py       # TODO: softmax and softmax cross-entropy
    └── network.py      # complete MLP and training loop
```

## What to implement

Look for the blocks marked `REPLACE NEXT PART WITH YOUR SOLUTION`.

In `mlp/layers.py`:

1. `Dense.forward` — compute `x W + b`.
2. `Dense.backward` — compute the gradients `dw`, `db` and `dx`.
3. `ReLU.forward` and `ReLU.backward`.
4. `Tanh.forward` and `Tanh.backward`.

In `mlp/losses.py`:

5. `softmax` — a numerically stable softmax for each row.
6. `softmax_cross_entropy` — mean cross-entropy loss and its gradient with
   respect to the logits.

Do not use PyTorch, TensorFlow, Keras or similar deep-learning frameworks. NumPy,
scikit-learn (for the dataset) and Matplotlib (for plotting) are allowed.

## Experiments

Use the options in `train.py` to compare:

- activation function: `--activation relu` or `--activation tanh`;
- weight initialization: `--init he` or `--init xavier`;
- learning rate: for example `--lr 0.01`, `--lr 0.1` or `--lr 1.0`;
- hidden units: for example `--hidden 4 4`, `--hidden 16 16` or `--hidden 64 64`;
- optional dataset: `--dataset circles`.

Example:

```bash
uv run python train.py --activation tanh --lr 0.05 --hidden 32 32 --dataset moons
```

Open `decision_boundary.png` to inspect the result. Report the final test
accuracy and explain how each change affects training and generalization.
