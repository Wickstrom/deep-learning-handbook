"""Generate the static SVG figures for Lecture 2: Neural Networks.

Run from the repository root:

    uv run python scripts/figures_02.py

The figures are written to ``slides/assets/02/`` and are loaded by
``slides/02-neural-networks.md``.  Every figure is reproducible from this
script.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "slides" / "assets" / "02"
OUT.mkdir(parents=True, exist_ok=True)

ACCENT = "#2563eb"
MUTED = "#94a3b8"
WARN = "#d97706"
GREEN = "#059669"
RED = "#dc2626"
INK = "#0f172a"
LIGHT_BLUE = "#dbeafe"
LIGHT_AMBER = "#fef3c7"
LIGHT_GREEN = "#dcfce7"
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


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def rounded_box(ax, x, y, w, h, text="", face="white", edge=ACCENT, lw=1.6,
                fontsize=14, text_color=INK, weight="normal"):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.03,rounding_size=0.14",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    if text:
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_color,
            fontweight=weight,
            zorder=3,
            linespacing=1.3,
        )
    return box


def arrow(ax, start, end, color="#6b7280", lw=1.8, style="-", mutation=15,
          connectionstyle="arc3", zorder=1, shrinkA=2, shrinkB=2):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation,
        color=color,
        linewidth=lw,
        linestyle=style,
        connectionstyle=connectionstyle,
        shrinkA=shrinkA,
        shrinkB=shrinkB,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_network(ax, xs, counts, ys_center=2.5, spacing=0.82, radius=0.22,
                 edge_color="#cbd5e1", node_face="#f8fafc", node_edge="#cbd5e1"):
    positions = []
    for x, n in zip(xs, counts):
        y0 = ys_center + (n - 1) * spacing / 2
        layer = [(x, y0 - i * spacing) for i in range(n)]
        positions.append(layer)
    for left, right in zip(positions[:-1], positions[1:]):
        for p in left:
            for q in right:
                ax.plot(
                    [p[0], q[0]],
                    [p[1], q[1]],
                    color=edge_color,
                    linewidth=0.8,
                    alpha=0.65,
                    zorder=0,
                )
    for layer in positions:
        for x, y in layer:
            ax.scatter(
                [x],
                [y],
                s=(radius * 72 * 1.25) ** 2,
                facecolor=node_face,
                edgecolor=node_edge,
                linewidth=1.2,
                zorder=4,
            )
    return positions


# ---------------------------------------------------------------------------
# F1: network overview with one-neuron callout
# ---------------------------------------------------------------------------


def figure_overview():
    fig, ax = plt.subplots(figsize=(11.2, 4.7))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5)
    ax.axis("off")

    xs = [1.15, 3.15, 5.05, 6.9]
    counts = [3, 4, 4, 2]
    pos = draw_network(ax, xs, counts, ys_center=2.65, spacing=0.8, radius=0.21)

    # Highlight one representative edge and one representative neuron.
    p_in = pos[0][1]
    p_hidden = pos[1][1]
    ax.plot(
        [p_in[0], p_hidden[0]],
        [p_in[1], p_hidden[1]],
        color=ACCENT,
        linewidth=2.8,
        zorder=3,
    )
    ax.scatter(
        [p_hidden[0]],
        [p_hidden[1]],
        s=(0.29 * 72 * 1.25) ** 2,
        facecolor=LIGHT_AMBER,
        edgecolor=WARN,
        linewidth=2.4,
        zorder=5,
    )
    ax.text(2.05, 3.48, "weight $w$", color=ACCENT, fontsize=13, ha="center")
    ax.text(3.58, 3.22, "$b,\\ \\varphi$", color="#b45309", fontsize=13.5, ha="left")

    labels = [
        "input\n$\\mathbf{x}$",
        "hidden\nlayer 1",
        "hidden\nlayer 2",
        "output\n$\\hat{\\mathbf{y}}$",
    ]
    for x, label in zip(xs, labels):
        ax.text(x, 0.5, label, ha="center", va="center", fontsize=13,
                color="#475569", linespacing=1.25)

    # Callout card.
    card = FancyBboxPatch(
        (7.55, 0.35),
        5.15,
        4.35,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(card)
    ax.annotate(
        "",
        xy=(7.52, 2.65),
        xytext=(7.12, 2.65),
        arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=1.2, linestyle="--"),
        zorder=2,
    )
    ax.text(7.85, 4.22, "One neuron", fontsize=17, fontweight="bold", color=INK, va="center")
    lines = [
        ("weights $w$: on the incoming edges", ACCENT),
        ("bias $b$: added inside the neuron", "#b45309"),
        ("pre-activation  $z = \\mathbf{w}^\\top \\mathbf{x} + b$", INK),
        ("activation  $a = \\varphi(z)$", INK),
        ("a layer stacks these neurons", "#64748b"),
    ]
    y = 3.58
    for text, color in lines:
        ax.text(7.85, y, text, fontsize=13.5, color=color, va="center")
        y -= 0.61

    save(fig, "overview.svg")


# ---------------------------------------------------------------------------
# F2: supervised learning loop
# ---------------------------------------------------------------------------


def figure_supervised():
    fig, ax = plt.subplots(figsize=(12.2, 3.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3.55)
    ax.axis("off")

    boxes = [
        (1.75, 2.45, "Data\n$(\\mathbf{x}_i, \\mathbf{y}_i)$", "white", ACCENT),
        (5.15, 2.45, "Model\n$f_{\\boldsymbol{\\theta}}(\\mathbf{x})$", "white", ACCENT),
        (8.55, 2.45, "Prediction\n$\\hat{\\mathbf{y}} = f_{\\boldsymbol{\\theta}}(\\mathbf{x})$", "white", ACCENT),
        (11.85, 2.45, "Loss\n$\\mathcal{L}(\\hat{\\mathbf{y}}, \\mathbf{y})$", "white", WARN),
    ]
    for x, y, text, face, edge in boxes:
        rounded_box(ax, x, y, 2.75, 1.2, text, face=face, edge=edge, fontsize=14.5)

    for (x1, y1, *_), (x2, y2, *_) in zip(boxes[:-1], boxes[1:]):
        arrow(ax, (x1 + 1.4, y1), (x2 - 1.4, y2), color="#64748b", lw=1.8, mutation=14)

    # Training feedback loop.
    rounded_box(
        ax,
        6.75,
        0.55,
        3.1,
        0.82,
        "Train: update $\\boldsymbol{\\theta}$",
        face="#f0fdf4",
        edge=GREEN,
        fontsize=14,
        text_color="#065f46",
    )
    arrow(
        ax,
        (11.85, 1.82),
        (8.35, 0.58),
        color=GREEN,
        lw=1.8,
        mutation=14,
        connectionstyle="arc3,rad=-0.16",
    )
    arrow(
        ax,
        (5.15, 0.58),
        (4.95, 1.82),
        color=GREEN,
        lw=1.8,
        mutation=14,
        connectionstyle="arc3,rad=-0.16",
    )

    save(fig, "supervised.svg")


# ---------------------------------------------------------------------------
# F3: neuron 2D boundary (also demo fallback)
# ---------------------------------------------------------------------------


def figure_neuron():
    grid = np.linspace(-3, 3, 200)
    xx, yy = np.meshgrid(grid, grid)
    w1, w2, b = 1.0, 1.0, 0.0
    zz = w1 * xx + w2 * yy + b
    pp = sigmoid(zz)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    cf = ax.contourf(xx, yy, pp, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.82)
    ax.contour(xx, yy, zz, levels=[0], colors="black", linewidths=2.2)
    ax.axhline(0, color="white", linewidth=0.6, alpha=0.5)
    ax.axvline(0, color="white", linewidth=0.6, alpha=0.5)

    # The weight vector is normal to the boundary.
    ax.annotate(
        "",
        xy=(0.95, 0.95),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.8),
        zorder=5,
    )
    ax.text(0.72, 1.2, "$\\mathbf{w}$", fontsize=14, color=INK, fontweight="bold")
    ax.annotate(
        "$z = 0$",
        xy=(-1.55, 1.55),
        xytext=(-2.55, 0.72),
        fontsize=13,
        color=INK,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=INK, linewidth=1.2),
        zorder=6,
    )

    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("Decision boundary $z = 0$ and activation $a = \\varphi(z)$", fontsize=12)
    fig.colorbar(cf, ax=ax, shrink=0.82, label="$a = \\varphi(z)$")
    fig.tight_layout()
    save(fig, "neuron.svg")


# ---------------------------------------------------------------------------
# F4: activation functions with derivatives (two slides, two panels each)
# ---------------------------------------------------------------------------


def _activation_figure(acts, name: str) -> None:
    z = np.linspace(-3, 3, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.7))
    for ax, (title, formula, note, fn, dfn) in zip(axes, acts):
        ax.plot(z, fn(z), color=ACCENT, linewidth=3.0, label="$\\varphi(z)$")
        ax.plot(z, dfn(z), color=WARN, linewidth=2.5, linestyle="--",
                label="$\\varphi^{\\prime}(z)$")
        ax.axhline(0, color="#e5e7eb", linewidth=1.0, zorder=0)
        ax.axvline(0, color="#e5e7eb", linewidth=1.0, zorder=0)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3.1, 3.5)
        ax.set_xticks([-3, 0, 3])
        ax.set_yticks([-2, 0, 2])
        ax.tick_params(labelsize=12)
        ax.text(0.5, 1.17, title, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=15.5, fontweight="bold")
        ax.text(0.5, 1.085, formula, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=13.5)
        ax.text(0.5, 1.015, note, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=12.5, color="#475569")
        ax.set_xlabel("$z$", fontsize=13)
        ax.set_ylabel("value", fontsize=13)
        ax.legend(frameon=False, fontsize=12, loc="upper left")
    fig.tight_layout()
    save(fig, name)


def figure_activations():
    acts_a = [
        (
            "linear",
            "$\\varphi(z) = z$",
            "range $(-\\infty, \\infty)$ · derivative $1$",
            lambda z: z,
            lambda z: np.ones_like(z),
        ),
        (
            "sigmoid",
            "$\\varphi(z) = 1/(1 + e^{-z})$",
            "range $(0, 1)$ · derivative $\\leq 0.25$",
            sigmoid,
            lambda z: sigmoid(z) * (1 - sigmoid(z)),
        ),
    ]
    acts_b = [
        (
            "tanh",
            "$\\varphi(z) = \\tanh(z)$",
            "range $(-1, 1)$ · derivative $\\leq 1$",
            np.tanh,
            lambda z: 1 - np.tanh(z) ** 2,
        ),
        (
            "ReLU",
            "$\\varphi(z) = \\max(0, z)$",
            "range $[0, \\infty)$ · derivative $0$ or $1$",
            lambda z: np.maximum(z, 0),
            lambda z: (z > 0).astype(float),
        ),
    ]
    _activation_figure(acts_a, "activations_a.svg")
    _activation_figure(acts_b, "activations_b.svg")


# ---------------------------------------------------------------------------
# F5: OR, AND, XOR with one neuron
# ---------------------------------------------------------------------------


def xor_axes(ax, title, boundary_sum, labels):
    grid = np.linspace(-0.55, 1.55, 160)
    gx, gy = np.meshgrid(grid, grid)
    zz = gx + gy - boundary_sum
    ax.contour(gx, gy, zz, levels=[0], colors="#111827", linewidths=2.3)
    points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    for label_value, color, marker in [(0, ACCENT, "o"), (1, WARN, "s")]:
        mask = labels == label_value
        ax.scatter(
            points[mask, 0],
            points[mask, 1],
            c=color,
            marker=marker,
            s=150,
            edgecolor="white",
            linewidth=1.8,
            zorder=4,
        )
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.55, 1.55)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.tick_params(labelsize=12)
    ax.set_xlabel("$x_1$", fontsize=13)
    ax.set_ylabel("$x_2$", fontsize=13)
    ax.set_title(title, fontsize=14.5)


def figure_stacking_fail():
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    xor_axes(axes[0], "OR — one line works", 0.5, np.array([0, 1, 1, 1]))
    xor_axes(axes[1], "AND — one line works", 1.5, np.array([0, 0, 0, 1]))
    xor_axes(axes[2], "XOR — no line works", 0.5, np.array([0, 1, 1, 0]))

    # Compact legend under the panels.
    h0 = axes[0].scatter([], [], c=ACCENT, marker="o", s=100, label="class 0")
    h1 = axes[0].scatter([], [], c=WARN, marker="s", s=100, label="class 1")
    fig.legend(
        [h0, h1],
        ["class 0", "class 1"],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=12.5,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, "stacking_fail.svg")


# ---------------------------------------------------------------------------
# F6: XOR hidden-layer solution (also demo fallback)
# ---------------------------------------------------------------------------


def figure_stacking_solution():
    grid = np.linspace(-0.55, 1.55, 260)
    gx, gy = np.meshgrid(grid, grid)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.7))
    ax = axes[0]
    z1 = gx + gy - 0.5
    z2 = gx + gy - 1.5
    ax.contourf(gx, gy, z1, levels=[-100, 0, 100], colors=["#eff6ff", "#f8fafc"], alpha=0.6)
    ax.contour(gx, gy, z1, levels=[0], colors=ACCENT, linewidths=1.8)
    ax.contour(gx, gy, z2, levels=[0], colors=WARN, linewidths=1.8)
    ax.set_title("two hidden boundaries", fontsize=11.5)

    ax = axes[1]
    band = ((gx + gy > 0.5) & (gx + gy < 1.5)).astype(float)
    ax.contourf(gx, gy, band, levels=[-0.5, 0.5, 1.5], colors=["#dbeafe", "#fde68a"])
    ax.contour(gx, gy, z1, levels=[0], colors=ACCENT, linewidths=1.4)
    ax.contour(gx, gy, z2, levels=[0], colors=WARN, linewidths=1.4)
    ax.set_title("output combines the regions", fontsize=11.5)

    points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    labels = np.array([0, 1, 1, 0])
    for ax in axes:
        for label_value, color, marker in [(0, ACCENT, "o"), (1, WARN, "s")]:
            mask = labels == label_value
            ax.scatter(
                points[mask, 0],
                points[mask, 1],
                c=color,
                marker=marker,
                s=95,
                edgecolor="white",
                linewidth=1.2,
                zorder=4,
            )
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(-0.55, 1.55)
        ax.set_aspect("equal")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")

    fig.tight_layout()
    save(fig, "stacking_solution.svg")


# ---------------------------------------------------------------------------
# F7: MLP diagram (equations live on the slide)
# ---------------------------------------------------------------------------


def figure_mlp():
    fig, ax = plt.subplots(figsize=(10.6, 3.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    xs = [1.6, 5.0, 8.4]
    counts = [3, 4, 2]
    pos = draw_network(ax, xs, counts, ys_center=2.05, spacing=0.7, radius=0.23)
    labels = ["input\n$\\mathbf{x}$", "hidden layer", "output\n$\\hat{\\mathbf{y}}$"]
    for x, label in zip(xs, labels):
        ax.text(x, 0.58, label, ha="center", va="center", fontsize=15,
                color="#334155", linespacing=1.3)
    save(fig, "mlp.svg")


# ---------------------------------------------------------------------------
# F8: softmax probability bars
# ---------------------------------------------------------------------------


def figure_softmax():
    names = ["cat", "dog", "bird"]
    logits = np.array([2.0, 1.0, -1.0])
    e = np.exp(logits - logits.max())
    probs = e / e.sum()

    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    bars = ax.bar(names, probs, color=ACCENT, width=0.56)
    for bar, value in zip(bars, probs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
        )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("probability", fontsize=13)
    ax.tick_params(labelsize=12.5)
    ax.set_title("logits $(2, 1, -1)$ → probabilities", fontsize=13)
    ax.axhline(0, color="#cbd5e1", linewidth=0.8)
    fig.tight_layout()
    save(fig, "softmax.svg")


# ---------------------------------------------------------------------------
# F9: forward and backward pass
# ---------------------------------------------------------------------------


def figure_forward_backward():
    fig, ax = plt.subplots(figsize=(11.6, 3.1))
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.15, 3.55)
    ax.axis("off")

    boxes = [
        (1.5, "Input\n$\\mathbf{x}$"),
        (4.25, "Layer 1\n$\\mathbf{z}^{(1)},\\ \\mathbf{a}^{(1)}$"),
        (7.0, "Layer 2\n$\\mathbf{z}^{(2)},\\ \\mathbf{a}^{(2)}$"),
        (9.75, "Softmax\n$\\hat{\\mathbf{y}}$"),
        (12.5, "Loss\n$\\mathcal{L}$"),
    ]
    for x, text in boxes:
        rounded_box(ax, x, 1.7, 2.05, 1.15, text, face="white", edge="#94a3b8",
                    fontsize=14)
    for (x1, _), (x2, _) in zip(boxes[:-1], boxes[1:]):
        arrow(ax, (x1 + 1.05, 1.7), (x2 - 1.05, 1.7), color="#64748b", lw=1.7,
              mutation=13)

    arrow(ax, (1.0, 3.05), (13.0, 3.05), color=ACCENT, lw=2.2, mutation=16)
    ax.text(7.0, 3.3, "forward: compute and cache", color=ACCENT,
            fontsize=14.5, ha="center", fontweight="bold")
    arrow(ax, (13.0, 0.4), (1.0, 0.4), color=WARN, lw=2.2, mutation=16)
    ax.text(7.0, 0.1, "backward: propagate gradients", color="#b45309",
            fontsize=14.5, ha="center", fontweight="bold")
    save(fig, "forward_backward.svg")


# ---------------------------------------------------------------------------
# F10: worked computation graph
# ---------------------------------------------------------------------------


def figure_computation_graph():
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    bw, bh = 3.0, 1.22
    xs = {"left": 1.9, "mid": 6.0, "right": 10.1}
    nodes = {
        "a": (xs["left"], 3.55, "$a = 2$", "$\\partial e/\\partial a = 2$"),
        "b": (xs["left"], 1.35, "$b = 1$", "$\\partial e/\\partial b = 2 + 3 = 5$"),
        "c": (xs["mid"], 3.55, "$c = a + b = 3$", "$\\partial e/\\partial c = d = 2$"),
        "d": (xs["mid"], 1.35, "$d = b + 1 = 2$", "$\\partial e/\\partial d = c = 3$"),
        "e": (xs["right"], 2.45, "$e = c \\cdot d = 6$", "$\\partial e/\\partial e = 1$"),
    }
    for key, (x, y, fwd, grad) in nodes.items():
        face = "#fffbeb" if key == "e" else "white"
        edge = WARN if key == "e" else "#94a3b8"
        rounded_box(ax, x, y, bw, bh, "", face=face, edge=edge, lw=2.0)
        ax.text(x, y + 0.25, fwd, ha="center", va="center", fontsize=16,
                color=INK, zorder=3)
        ax.text(x, y - 0.29, grad, ha="center", va="center", fontsize=13,
                color="#b45309", zorder=3)

    def edge(src, dst, label, lx, ly):
        x1, y1 = nodes[src][0], nodes[src][1]
        x2, y2 = nodes[dst][0], nodes[dst][1]
        dx, dy = x2 - x1, y2 - y1
        length = (dx ** 2 + dy ** 2) ** 0.5
        ux, uy = dx / length, dy / length
        sx = (bw / 2) / abs(ux) if abs(ux) > 1e-9 else 1e9
        sy = (bh / 2) / abs(uy) if abs(uy) > 1e-9 else 1e9
        s = min(sx, sy)
        start_pt = (x1 + ux * (s + 0.04), y1 + uy * (s + 0.04))
        end_pt = (x2 - ux * (s + 0.07), y2 - uy * (s + 0.07))
        arrow(ax, start_pt, end_pt, color="#475569", lw=2.3, mutation=20,
              zorder=5, shrinkA=0, shrinkB=0)
        ax.text(lx, ly, label, fontsize=15.5, color="#334155", ha="center",
                va="center", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    edge("a", "c", "$1$", 3.95, 3.84)
    edge("b", "c", "$1$", 3.72, 2.56)
    edge("b", "d", "$1$", 3.95, 1.66)
    edge("c", "e", "$d$", 8.2, 3.39)
    edge("d", "e", "$c$", 8.2, 1.51)

    ax.text(0.05, 4.72,
            "forward value (dark)  \u00b7  backward gradient (amber)  \u00b7  edge label = $\\partial$(child)/$\\partial$(parent)",
            fontsize=12.0, color="#64748b", va="center")
    save(fig, "computation_graph.svg")


# ---------------------------------------------------------------------------
# F11: layer backward pass
# ---------------------------------------------------------------------------


def figure_layer_backward():
    fig, ax = plt.subplots(figsize=(12.9, 4.0))
    ax.set_xlim(-0.15, 16.45)
    ax.set_ylim(0, 3.95)
    ax.axis("off")

    xs = [4.3, 9.25, 14.2]
    bw = 4.2
    top_y = 2.9
    bot_y = 1.0
    top = [
        "$\\mathbf{a}$",
        "$\\mathbf{z} = \\mathbf{W}\\mathbf{a} + \\mathbf{b}$",
        "$\\mathbf{a}_{\\mathrm{out}} = \\varphi(\\mathbf{z})$",
    ]
    for x, text in zip(xs, top):
        rounded_box(ax, x, top_y, bw, 1.08, text, face="#eff6ff", edge=ACCENT,
                    fontsize=16, lw=1.7)
    for x1, x2 in zip(xs[:-1], xs[1:]):
        arrow(ax, (x1 + bw / 2, top_y), (x2 - bw / 2, top_y), color=ACCENT,
              lw=2.0, mutation=16)

    bottom = [
        "$\\partial \\mathcal{L}/\\partial \\mathbf{W} = (\\partial \\mathcal{L}/\\partial \\mathbf{z})\\,\\mathbf{a}^\\top$\n$\\partial \\mathcal{L}/\\partial \\mathbf{b} = \\partial \\mathcal{L}/\\partial \\mathbf{z}$\n$\\partial \\mathcal{L}/\\partial \\mathbf{a} = \\mathbf{W}^\\top (\\partial \\mathcal{L}/\\partial \\mathbf{z})$",
        "$\\partial \\mathcal{L}/\\partial \\mathbf{z} = (\\partial \\mathcal{L}/\\partial \\mathbf{a}_{\\mathrm{out}}) \\odot \\varphi^{\\prime}(\\mathbf{z})$",
        "$\\partial \\mathcal{L}/\\partial \\mathbf{a}_{\\mathrm{out}}$",
    ]
    for x, text in zip(xs, bottom):
        rounded_box(ax, x, bot_y, bw, 1.48, text, face="#fffbeb", edge=WARN,
                    fontsize=13.2, lw=1.7)
    for x1, x2 in zip(xs[1:], xs[:-1]):
        arrow(ax, (x1 - bw / 2, bot_y), (x2 + bw / 2, bot_y), color=WARN,
              lw=2.0, mutation=16)

    ax.text(0.0, top_y, "forward", color=ACCENT, fontsize=14, fontweight="bold",
            ha="left", va="center")
    ax.text(0.0, bot_y, "backward", color="#b45309", fontsize=14, fontweight="bold",
            ha="left", va="center")
    save(fig, "layer_backward.svg")


# ---------------------------------------------------------------------------
# F12: modules with forward and backward contracts
# ---------------------------------------------------------------------------


def figure_modules():
    fig, ax = plt.subplots(figsize=(11.2, 3.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    boxes = [(2.0, "Layer 1"), (6.0, "Layer 2"), (10.0, "Loss")]
    for x, text in boxes:
        rounded_box(
            ax,
            x,
            1.7,
            2.8,
            1.1,
            text,
            face="#f8fafc",
            edge="#64748b",
            fontsize=16,
            lw=1.6,
            weight="bold",
        )

    arrow(ax, (1.4, 2.85), (10.6, 2.85), color=ACCENT, lw=2.4, mutation=17)
    ax.text(6.0, 3.18, "forward(x): returns output", color=ACCENT,
            fontsize=14.5, ha="center", fontweight="bold")
    arrow(ax, (10.6, 0.55), (1.4, 0.55), color=WARN, lw=2.4, mutation=17)
    ax.text(6.0, 0.2, "backward(grad): returns gradients", color="#b45309",
            fontsize=14.5, ha="center", fontweight="bold")
    save(fig, "modules.svg")


# ---------------------------------------------------------------------------
# F13: training by gradient descent (one-dimensional sketch)
# ---------------------------------------------------------------------------


def figure_gradient_descent():
    theta = np.linspace(-3.0, 3.0, 400)
    loss = 0.28 * (theta - 1.2) ** 2 + 0.35

    # A few gradient-descent iterates on the quadratic.
    lr = 0.4
    pts = [-2.2]
    for _ in range(4):
        t = pts[-1]
        pts.append(t - lr * 1.0 * (t - 1.2))
    vals = [0.28 * (t - 1.2) ** 2 + 0.35 for t in pts]

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.plot(theta, loss, color=ACCENT, linewidth=2.8)
    for k in range(len(pts) - 1):
        x0, x1 = pts[k], pts[k + 1]
        y0, y1 = vals[k], vals[k + 1]
        ax.plot([x0, x1], [y0, y0], color="#94a3b8", linestyle="--", linewidth=1.5)
        ax.plot([x1, x1], [y0, y1], color="#94a3b8", linestyle="--", linewidth=1.5)
    for k, (x, y) in enumerate(zip(pts, vals)):
        ax.scatter([x], [y], color=WARN, s=58, zorder=5, edgecolor="white", linewidth=1.2)
    ax.text(-2.2, 4.05, "$\\boldsymbol{\\theta}_0$", fontsize=15, color=INK, ha="center", va="bottom")
    ax.scatter([1.2], [0.35], color=INK, s=50, zorder=5)
    ax.text(1.2, 0.55, "$\\boldsymbol{\\theta}^*$", fontsize=15, color=INK, ha="center", va="bottom")
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(0, 4.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("$\\boldsymbol{\\theta}$", fontsize=15)
    ax.set_ylabel("$\\mathcal{L}(\\boldsymbol{\\theta})$", fontsize=15)
    fig.tight_layout()
    save(fig, "gradient_descent.svg")


# ---------------------------------------------------------------------------
# F14b: depth and space folding (sawtooth example)
# ---------------------------------------------------------------------------


def figure_depth_folding():
    x = np.linspace(0.0, 1.0, 1600)

    def tent(z):
        return 2.0 * np.maximum(z, 0.0) - 4.0 * np.maximum(z - 0.5, 0.0)

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.3), sharey=True)
    y = x.copy()
    for i, ax in enumerate(axes):
        y = tent(y)
        ax.plot(x, y, color=ACCENT, linewidth=2.4)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.08, 1.1)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=11)
        ax.set_xlabel("$x$", fontsize=13)
        if i == 0:
            ax.set_ylabel("$g^{\\circ m}(x)$", fontsize=13)
        ax.set_title(f"$m = {i + 1}$  \u00b7  {2 ** (i + 1)} pieces",
                     fontsize=13.5, fontweight="bold", pad=10)
    fig.tight_layout(w_pad=1.6)
    save(fig, "depth_folding.svg")


# ---------------------------------------------------------------------------
# F15: path enumeration versus reverse-mode reuse
# ---------------------------------------------------------------------------


def figure_paths():
    fig, ax = plt.subplots(figsize=(11.6, 3.4))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    def graph(x0, backward=False):
        xs = [x0 + 0.95 * i for i in range(5)]
        ys = [0.82, 1.98]
        # Edges between adjacent columns.
        for i in range(4):
            for y1 in ys:
                for y2 in ys:
                    if backward:
                        arrow(ax, (xs[i + 1], y2), (xs[i], y1), color=WARN, lw=1.25,
                              mutation=10, zorder=1)
                    else:
                        ax.plot([xs[i], xs[i + 1]], [y1, y2], color="#cbd5e1",
                                linewidth=0.9, alpha=0.85, zorder=1)
        return xs, ys

    # Left: many exponential paths; highlight one.
    xs, ys = graph(0.75)
    path = [(xs[0], ys[0]), (xs[1], ys[1]), (xs[2], ys[0]), (xs[3], ys[1]), (xs[4], ys[0])]
    ax.plot([p[0] for p in path], [p[1] for p in path], color=RED, linewidth=2.6,
            zorder=3, solid_capstyle="round")
    for x in xs:
        for y in ys:
            on = any(abs(x - px) < 1e-6 and abs(y - py) < 1e-6 for px, py in path)
            ax.scatter([x], [y], s=170 if on else 120,
                       facecolor=RED if on else "white",
                       edgecolor=RED if on else "#94a3b8",
                       linewidth=1.8, zorder=4)
    ax.text(2.65, 3.14, "Enumerate paths", ha="center", fontsize=16, fontweight="bold", color=INK)
    ax.text(2.65, 2.72, "$2^L$ paths \u2014 exponential", ha="center", fontsize=13.5, color=RED)
    ax.text(2.65, 0.2, "one path of $2^4 = 16$", ha="center", fontsize=13, color="#475569")

    # Divider.
    ax.plot([6.08, 6.08], [0.55, 2.55], color="#e2e8f0", linewidth=1.4)

    # Right: one backward sweep reuses each node gradient.
    xs, ys = graph(6.75, backward=True)
    for x in xs:
        for y in ys:
            ax.scatter([x], [y], s=140, facecolor=LIGHT_AMBER, edgecolor=WARN,
                       linewidth=1.8, zorder=4)
    ax.text(9.55, 3.14, "Backpropagation", ha="center", fontsize=16, fontweight="bold", color=INK)
    ax.text(9.55, 2.72, "each node gradient once", ha="center", fontsize=13.5, color="#b45309")
    ax.text(9.55, 0.2, "one backward pass \u00b7 linear in $L$", ha="center", fontsize=13, color="#475569")

    save(fig, "paths.svg")


# ---------------------------------------------------------------------------
# F14: two problems of deep networks
# ---------------------------------------------------------------------------


def figure_deep_problems():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))

    ax = axes[0]
    depth = np.arange(1, 13)
    worst = 0.25 ** depth
    ax.semilogy(depth, worst, color=RED, linewidth=2.6, marker="o", markersize=5)
    ax.set_title("vanishing gradient (sigmoid)", fontsize=13.5)
    ax.set_xlabel("layers back", fontsize=12.5)
    ax.set_ylabel("gradient scale", fontsize=12.5)
    ax.tick_params(labelsize=11)
    ax.set_xticks([1, 4, 8, 12])
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.text(1.15, 1.6e-7, "each layer $\\leq 0.25\\times$", fontsize=12.5, color="#475569")

    ax = axes[1]
    epochs = np.linspace(0, 10, 120)
    train = 0.9 * np.exp(-epochs / 2.2) + 0.08
    test = 0.9 * np.exp(-epochs / 1.7) + 0.08 + 0.018 * np.maximum(0, epochs - 3.2) ** 1.7
    ax.plot(epochs, train, color=ACCENT, linewidth=2.6, label="training")
    ax.plot(epochs, test, color=WARN, linewidth=2.6, label="validation")
    ax.fill_between(epochs, train, test, where=test > train, color=LIGHT_AMBER, alpha=0.7)
    ax.set_title("overfitting (schematic)", fontsize=13.5)
    ax.set_xlabel("training time", fontsize=12.5)
    ax.set_ylabel("error", fontsize=12.5)
    ax.tick_params(labelsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=11.5, loc="upper right")

    fig.tight_layout()
    save(fig, "deep_problems.svg")


def main():
    figure_overview()
    figure_supervised()
    figure_neuron()
    figure_activations()
    figure_stacking_fail()
    figure_stacking_solution()
    figure_mlp()
    figure_softmax()
    figure_forward_backward()
    figure_computation_graph()
    figure_depth_folding()
    figure_layer_backward()
    figure_modules()
    figure_gradient_descent()
    figure_paths()
    figure_deep_problems()


if __name__ == "__main__":
    main()
