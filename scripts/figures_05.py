"""Generate the static figures for Lecture 5: Visualization and Uncertainty.

Run from the repository root:

    uv run python scripts/figures_05.py

The figures are written to ``exercises/assets/05/`` and are loaded by
``exercises/05-visualization-and-uncertainty-understanding.md``. Every figure is
reproducible from this script.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "exercises" / "assets" / "05"
OUT.mkdir(parents=True, exist_ok=True)

ACCENT = "#2563eb"
WARN = "#d97706"
INK = "#0f172a"
GRID = "#e2e8f0"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#d1d5db",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "svg.fonttype": "path",
    }
)


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def draw_saliency_data(name: str, *, w2: float, b: float) -> None:
    rng = np.random.default_rng(7)
    n = 22

    # Feature x1 overlaps for the two classes; feature x2 separates them.
    x1 = rng.normal(3.0, 1.5, 2 * n)
    x2_class0 = rng.normal(4.0, 0.45, n)
    x2_class1 = rng.normal(1.0, 0.45, n)
    x1_class0, x1_class1 = x1[:n], x1[n:]
    x2_class0 = np.clip(x2_class0, 3.1, 5.0)
    x2_class1 = np.clip(x2_class1, 0.0, 1.9)

    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    ax.scatter(
        x1_class0,
        x2_class0,
        s=46,
        facecolor="#93c5fd",
        edgecolor=ACCENT,
        linewidth=1.1,
        label="Class 1",
        zorder=3,
    )
    ax.scatter(
        x1_class1,
        x2_class1,
        s=46,
        facecolor="#fcd34d",
        edgecolor=WARN,
        linewidth=1.1,
        label="Class 2",
        zorder=3,
    )

    xs = np.linspace(0.2, 5.8, 100)
    # Decision boundary for 0.5*x1 + w2*x2 + b = 0.
    ax.plot(xs, -(b + 0.5 * xs) / w2, color=INK, linestyle="--", linewidth=1.8,
            label=r"$\hat{y}=0$")

    ax.scatter([2.0], [3.0], s=190, marker="*", facecolor=INK, edgecolor="white",
               linewidth=1.0, zorder=5)
    ax.annotate(r"input $\mathbf{x}=(2,3)$", (2.0, 3.0), textcoords="offset points",
                xytext=(10, 10), fontsize=11, color=INK)

    ax.set_xlim(0, 6)
    ax.set_ylim(-0.3, 5.3)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    ax.legend(loc="upper right", frameon=False, fontsize=11, handles=None)
    fig.tight_layout()
    save(fig, name)


def figures_saliency_data() -> None:
    draw_saliency_data("saliency_data_positive.svg", w2=2.0, b=-6.5)
    draw_saliency_data("saliency_data_negative.svg", w2=-2.0, b=3.5)


if __name__ == "__main__":
    figures_saliency_data()
