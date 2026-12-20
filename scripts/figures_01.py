"""Generate the SVG figures for Lecture 1 (Introduction to Deep Learning)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "slides" / "assets" / "01"
OUT.mkdir(parents=True, exist_ok=True)

ACCENT = "#2563eb"
MUTED = "#94a3b8"
WARN = "#d97706"


def imagenet_chart():
    models = [
        "2010\nshallow",
        "2011\nshallow",
        "2012\nAlexNet (8)",
        "2013\nZFNet (8)",
        "2014\nVGG (19)",
        "2014\nGoogLeNet (22)",
        "2015\nResNet (152)",
    ]
    errors = [28.2, 25.8, 16.4, 11.7, 7.3, 6.7, 3.57]
    colors = [MUTED, MUTED, ACCENT, ACCENT, ACCENT, ACCENT, WARN]

    fig, ax = plt.subplots(figsize=(10.2, 4.3))
    bars = ax.bar(range(len(errors)), errors, color=colors, width=0.68)
    for bar, value in zip(bars, errors):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.7,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#111827",
        )
    ax.set_xticks(range(len(models)), models, fontsize=10)
    ax.set_ylabel("top-5 error (%)")
    ax.set_ylim(0, 33)
    ax.set_title(
        "ImageNet classification: five years from hand-crafted to deep",
        fontsize=13,
        fontweight="bold",
    )
    ax.annotate(
        "deep networks",
        xy=(3.0, 27.5),
        xytext=(4.4, 30.0),
        fontsize=10,
        color="#374151",
        arrowprops=dict(arrowstyle="->", color="#9ca3af"),
    )
    ax.axhline(25.8, color="#e5e7eb", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(colors="#374151")
    fig.tight_layout()
    fig.savefig(OUT / "imagenet_chart.svg", format="svg", bbox_inches="tight")
    plt.close(fig)


def hierarchy_chart():
    stages = [
        ("pixels", "raw intensities", "#e5e7eb"),
        ("edges", "oriented gradients", "#bfdbfe"),
        ("textures", "repeated patterns", "#93c5fd"),
        ("parts", "eyes, wheels, leaves", "#60a5fa"),
        ("objects", "cats, cars, faces", "#2563eb"),
    ]
    fig, ax = plt.subplots(figsize=(11.0, 2.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (name, sub, color) in enumerate(stages):
        x = 0.15 + i * 2.0
        box = plt.Rectangle(
            (x, 0.55), 1.55, 0.9, facecolor=color, edgecolor="none", alpha=0.9
        )
        ax.add_patch(box)
        ax.text(
            x + 0.775,
            1.0,
            name,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="white" if i >= 3 else "#1f2937",
        )
        ax.text(
            x + 0.775,
            0.28,
            sub,
            ha="center",
            va="center",
            fontsize=9,
            color="#4b5563",
        )
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x + 1.95, 1.0),
                xytext=(x + 1.7, 1.0),
                arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.2),
            )
    ax.text(
        9.85,
        1.75,
        "increasing abstraction  →",
        ha="right",
        va="center",
        fontsize=10,
        color="#6b7280",
    )
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "hierarchy.svg", format="svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    imagenet_chart()
    hierarchy_chart()
    for path in OUT.glob("*.svg"):
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(
            "\n".join(line.rstrip() for line in lines) + "\n",
            encoding="utf-8",
        )
    print(f"Wrote figures to {OUT}")
