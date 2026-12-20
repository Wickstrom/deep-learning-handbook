"""Train logistic regression on two moons and save a decision-boundary plot.

Run with ``uv run python train.py``. Use ``--help`` to see all options.

The model, data loading and plotting are complete. You only need to fill in
``train_and_evaluate`` and ``evaluate`` below.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import load_dataset
from model import LogisticRegression


def evaluate(model, x, y):
    """Return ``(mean_loss, accuracy)`` of ``model`` on ``(x, y)``.

    Use the already implemented ``model.loss(x, y)`` and
    ``model.accuracy(x, y)``.
    """
    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    raise NotImplementedError("TODO: implement the evaluation loop")
    ######################################################
    ######################################################


def train_and_evaluate(
    model,
    x_train,
    y_train,
    x_test,
    y_test,
    epochs=100,
    batch_size=32,
    learning_rate=0.5,
    seed=0,
    verbose=True,
):
    """Run the training loop and evaluate after every epoch.

    Training loop: for each epoch, shuffle the training samples, split them
    into mini-batches of ``batch_size``, and for each batch call
    ``model.loss_and_grad(x_batch, y_batch)`` followed by
    ``model.step(learning_rate)``.

    Evaluation: after each epoch, call ``evaluate`` on the training and test
    sets and store the results in the history.

    Returns a history dict with the keys ``"loss"``, ``"train_acc"`` and
    ``"test_acc"`` (one value per epoch).
    """
    n_samples = x_train.shape[0]
    rng = np.random.default_rng(seed)
    history = {"loss": [], "train_acc": [], "test_acc": []}

    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    raise NotImplementedError("TODO: implement the training loop")
    ######################################################
    ######################################################

    return history


def plot_decision_boundary(model, x, y, output_path, title):
    """Plot the decision regions and the data points."""
    pad = 0.5
    x_min, x_max = x[:, 0].min() - pad, x[:, 0].max() + pad
    y_min, y_max = x[:, 1].min() - pad, x[:, 1].max() + pad
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    probabilities = model.forward(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, probabilities, levels=20, cmap="RdBu_r", alpha=0.55)
    scatter = ax.scatter(x[:, 0], x[:, 1], c=y, cmap="RdBu_r", edgecolor="k", s=16)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title(title)
    ax.legend(*scatter.legend_elements(), title="Class", loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["moons", "circles"], default="moons")
    parser.add_argument("--lr", type=float, default=0.5, help="learning rate")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("decision_boundary.png"),
        help="path for the decision-boundary plot",
    )
    args = parser.parse_args()

    x_train, y_train, x_test, y_test = load_dataset(args.dataset)
    print(f"dataset: {args.dataset}")
    print(f"train: {x_train.shape[0]} samples | test: {x_test.shape[0]} samples")

    model = LogisticRegression(n_features=x_train.shape[1], seed=args.seed)
    history = train_and_evaluate(
        model,
        x_train,
        y_train,
        x_test,
        y_test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )

    final_train = history["train_acc"][-1]
    final_test = history["test_acc"][-1]
    print(f"final train accuracy: {final_train:.3f}")
    print(f"final test accuracy:  {final_test:.3f}")

    title = f"logistic regression, {args.dataset}, lr={args.lr}"
    plot_decision_boundary(model, x_test, y_test, args.output, title)
    print(f"saved plot to {args.output}")


if __name__ == "__main__":
    main()
