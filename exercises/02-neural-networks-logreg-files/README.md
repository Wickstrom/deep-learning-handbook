# Lecture 2 practical exercise — logistic regression loops

Train a logistic regression model on two moons with NumPy. The model
(`model.py`, one sigmoid output with mean squared error — the same pieces as
the Lecture 1 practical), the data loading (`data.py`) and the plotting are
complete. You fill in only the **training loop** and the **evaluation loop** in
`train.py`.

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
uv run python train.py
```

- `uv sync` creates a local `.venv` and installs NumPy, scikit-learn and
  Matplotlib from `pyproject.toml`.
- `uv run python ...` runs a script inside that environment. You do not need to
  activate the environment or use `pip` manually.
- `train.py` trains on two moons and saves `decision_boundary.png`.

## What to implement

Look for the blocks marked `REPLACE NEXT PART WITH YOUR SOLUTION` in
`train.py`:

1. `evaluate(model, x, y)` — return the mean loss and accuracy on `(x, y)`
   using `model.loss` and `model.accuracy`.
2. `train_and_evaluate(...)` — for each epoch: shuffle the training samples,
   split them into mini-batches, compute the loss and gradients with
   `model.loss_and_grad`, and update the model with `model.step`. After each
   epoch, evaluate on the training and test sets and record the history.

Do not use PyTorch, TensorFlow, Keras or similar deep-learning frameworks.
NumPy, scikit-learn (for the dataset) and Matplotlib (for plotting) are
allowed.

## Experiments

Use the options in `train.py` to compare:

- learning rate: `--lr 0.1`, `--lr 0.5` or `--lr 2.0`;
- batch size: `--batch-size 16` or `--batch-size 128`;
- optional dataset: `--dataset circles`.

Example:

```bash
uv run python train.py --lr 0.5 --batch-size 32 --dataset moons
```

Open `decision_boundary.png`: the decision boundary of a logistic regression
model is a straight line. Report the final test accuracy and compare with the
multilayer perceptron from the other practical exercise.
