# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
# ]
# ///
#
# Interactive neuron demo for Lecture 2: Neural Networks.
#
# Move the sliders to change the weights and bias of one neuron. The black line
# is the decision boundary z = 0; the background shows the activation a = φ(z).
#
#     uv run marimo edit notebooks/02/neuron_demo.py
#
#     uv run marimo export html-wasm notebooks/02/neuron_demo.py \
#         -o build/02/neural-networks/demos/neuron --mode run --no-show-code

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


with app.setup:
    import math

    import marimo as mo

    LIM = 3.0
    N = 31

    LOW = (147, 197, 253)     # blue-300
    MID = (255, 255, 255)     # white
    HIGH = (251, 191, 36)     # amber-400

    def sigmoid(z: float) -> float:
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def activate(name: str, z: float) -> float:
        if name == "sigmoid":
            return sigmoid(z)
        if name == "tanh":
            return math.tanh(z)
        if name == "ReLU":
            return max(0.0, z)
        return z

    def mix(c1, c2, t: float):
        t = max(0.0, min(1.0, t))
        return tuple(round(a + (b - a) * t) for a, b in zip(c1, c2))

    def heat_color(t: float) -> str:
        t = max(0.0, min(1.0, t))
        if t < 0.5:
            r, g, b = mix(LOW, MID, t * 2.0)
        else:
            r, g, b = mix(MID, HIGH, (t - 0.5) * 2.0)
        return f"rgb({r},{g},{b})"

    def clip_line(w1: float, w2: float, b: float):
        """Return the two endpoints of w1*x1 + w2*x2 + b = 0 inside the box."""
        if abs(w1) < 1e-9 and abs(w2) < 1e-9:
            return None
        pts = []
        if abs(w2) > 1e-9:
            for x1 in (-LIM, LIM):
                x2 = -(w1 * x1 + b) / w2
                if -LIM <= x2 <= LIM:
                    pts.append((x1, x2))
        if abs(w1) > 1e-9:
            for x2 in (-LIM, LIM):
                x1 = -(w2 * x2 + b) / w1
                if -LIM <= x1 <= LIM:
                    pts.append((x1, x2))
        unique = []
        for p in pts:
            if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 1e-6 for q in unique):
                unique.append(p)
        if len(unique) < 2:
            return None
        if len(unique) > 2:
            unique.sort(key=lambda p: (p[0] - unique[0][0]) ** 2 + (p[1] - unique[0][1]) ** 2)
        return unique[0], unique[-1]

    def neuron_svg(w1: float, w2: float, b: float, act: str) -> str:
        size = 390
        left = 45
        top = 22
        cell = size / N

        def px(x1: float) -> float:
            return left + (x1 + LIM) / (2 * LIM) * size

        def py(x2: float) -> float:
            return top + (LIM - x2) / (2 * LIM) * size

        values = []
        for i in range(N):
            for j in range(N):
                x1 = -LIM + (j + 0.5) * (2 * LIM / N)
                x2 = LIM - (i + 0.5) * (2 * LIM / N)
                values.append(activate(act, w1 * x1 + w2 * x2 + b))

        lo = min(values)
        hi = max(values)
        span = hi - lo if hi - lo > 1e-9 else 1.0

        rects = []
        idx = 0
        for i in range(N):
            y = top + i * cell
            for j in range(N):
                val = (values[idx] - lo) / span
                idx += 1
                x = left + j * cell
                rects.append(
                    f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell + 0.3:.2f}" '
                    f'height="{cell + 0.3:.2f}" fill="{heat_color(val)}"/>'
                )

        # Axes and frame.
        frame = (
            f'<rect x="{left}" y="{top}" width="{size}" height="{size}" '
            'fill="none" stroke="#94a3b8" stroke-width="1"/>'
        )
        guides = [
            f'<line x1="{px(0):.2f}" y1="{top}" x2="{px(0):.2f}" y2="{top + size}" '
            'stroke="#ffffff" stroke-width="1" opacity="0.55"/>',
            f'<line x1="{left}" y1="{py(0):.2f}" x2="{left + size}" y2="{py(0):.2f}" '
            'stroke="#ffffff" stroke-width="1" opacity="0.55"/>',
        ]
        ticks = []
        for v in (-3, 0, 3):
            ticks.append(
                f'<text x="{px(v):.1f}" y="{top + size + 16}" font-size="12" '
                f'fill="#64748b" text-anchor="middle">{v}</text>'
            )
            ticks.append(
                f'<text x="{left - 10}" y="{py(v) + 4:.1f}" font-size="12" '
                f'fill="#64748b" text-anchor="end">{v}</text>'
            )
        axis_labels = (
            f'<text x="{left + size / 2}" y="{top + size + 34}" font-size="13" '
            'fill="#334155" text-anchor="middle">x₁</text>'
            f'<text x="14" y="{top + size / 2}" font-size="13" '
            'fill="#334155" text-anchor="middle" transform="rotate(-90 14 '
            f'{top + size / 2})">x₂</text>'
        )

        line = ""
        seg = clip_line(w1, w2, b)
        if seg is not None:
            (x1a, x2a), (x1b, x2b) = seg
            line = (
                f'<line x1="{px(x1a):.2f}" y1="{py(x2a):.2f}" '
                f'x2="{px(x1b):.2f}" y2="{py(x2b):.2f}" '
                'stroke="#111827" stroke-width="3" stroke-linecap="round"/>'
            )
        else:
            line = (
                f'<text x="{left + size / 2}" y="{top + 28}" font-size="13" '
                'fill="#111827" text-anchor="middle">w = 0: z = b is constant</text>'
            )

        return (
            f'<svg viewBox="0 0 470 455" width="100%" '
            'style="display:block;margin:0 auto;max-width:395px;height:auto;" '
            'xmlns="http://www.w3.org/2000/svg">'
            + f'<rect x="0" y="0" width="470" height="455" fill="#ffffff"/>'
            + "".join(rects)
            + frame
            + "".join(guides)
            + line
            + "".join(ticks)
            + axis_labels
            + "</svg>"
        )


@app.cell
def _(mo):
    mo.Html(
        "<style>"
        ".sm\\:pt-8 { padding-top: 4px !important; }"
        ".sm\\:pb-12 { padding-bottom: 4px !important; }"
        ".sm\\:px-16, .md\\:px-20, .xl\\:px-24 { padding-left: 24px !important; padding-right: 24px !important; }"
        "</style>"
    )
    return


@app.cell
def _(mo):
    w1 = mo.ui.slider(-3.0, 3.0, step=0.5, value=1.0, label="w₁", show_value=True)
    w2 = mo.ui.slider(-3.0, 3.0, step=0.5, value=1.0, label="w₂", show_value=True)
    b = mo.ui.slider(-3.0, 3.0, step=0.5, value=0.0, label="bias b", show_value=True)
    act = mo.ui.dropdown(
        options=["linear", "sigmoid", "tanh", "ReLU"],
        value="sigmoid",
        label="activation φ",
    )
    return


@app.cell
def _(act, b, mo, w1, w2):
    w1v, w2v, bv = float(w1.value), float(w2.value), float(b.value)
    actv = str(act.value)

    svg = neuron_svg(w1v, w2v, bv, actv)
    z0 = bv
    a0 = activate(actv, z0)
    terms = (
        f"z = {w1v:.1f}·x₁ {'+' if w2v >= 0 else '−'} {abs(w2v):.1f}·x₂ "
        f"{'+' if bv >= 0 else '−'} {abs(bv):.1f}"
    )
    readout = mo.Html(
        f"""
        <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:#334155;line-height:1.55;min-width:210px;">
          <div><strong>{terms}</strong></div>
          <div>black line: z = 0</div>
          <div>at <strong>x</strong> = (0, 0): z = {z0:.1f}</div>
          <div>a = φ(z) = <span style="color:#b45309;"><strong>{a0:.2f}</strong></span></div>
        </div>
        """
    )
    controls = mo.vstack([w1, w2, b, act, readout], align="start", gap=0.7)
    mo.hstack([controls, mo.Html(svg)], justify="center", align="start", gap=1.2)
    return


if __name__ == "__main__":
    app.run()
