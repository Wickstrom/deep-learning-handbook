"""Train the MLP on two moons and save a decision-boundary plot.

Run with ``uv run python train.py``. Use ``--help`` to see all options.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mlp.data import load_dataset
from mlp.network import MLP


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
    probabilities = model.predict_proba(grid)[:, 1].reshape(xx.shape)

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
    parser.add_argument("--activation", choices=["relu", "tanh"], default="relu")
    parser.add_argument("--init", choices=["he", "xavier"], default="he")
    parser.add_argument(
        "--hidden",
        type=int,
        nargs=2,
        metavar=("H1", "H2"),
        default=[16, 16],
        help="number of units in each hidden layer",
    )
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate")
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

    model = MLP(
        hidden_sizes=tuple(args.hidden),
        activation=args.activation,
        init=args.init,
        seed=args.seed,
    )
    history = model.train(
        x_train,
        y_train,
        x_test,
        y_test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )

    final_train = history["train_acc"][-1]
    final_test = history["test_acc"][-1]
    print(f"final train accuracy: {final_train:.3f}")
    print(f"final test accuracy:  {final_test:.3f}")

    title = (
        f"{args.dataset}, {args.activation}, {args.init}, "
        f"hidden={tuple(args.hidden)}, lr={args.lr}"
    )
    plot_decision_boundary(model, x_test, y_test, args.output, title)
    print(f"saved plot to {args.output}")


if __name__ == "__main__":
    main()
