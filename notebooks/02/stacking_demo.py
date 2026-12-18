# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
# ]
# ///
#
# Interactive stacking-neurons demo for Lecture 2: Neural Networks.
#
# Step through XOR: data → one neuron fails → two hidden units → new hidden
# representation → output solves the problem. At most two panels are visible.
#
#     uv run marimo edit notebooks/02/stacking_demo.py
#
#     uv run marimo export html-wasm notebooks/02/stacking_demo.py \
#         -o build/02/neural-networks/demos/stacking --mode run --no-show-code

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


with app.setup:
    import marimo as mo

    BLUE = "#2563eb"
    AMBER = "#d97706"
    INK = "#111827"

    POINTS = [(0.0, 0.0, 0), (1.0, 0.0, 1), (0.0, 1.0, 1), (1.0, 1.0, 0)]
    VIEW = 320
    PLOT_LEFT = 40
    PLOT_TOP = 26
    PLOT_SIZE = 250

    def ix(x: float, lo: float = -0.5, hi: float = 1.5) -> float:
        return PLOT_LEFT + (x - lo) / (hi - lo) * PLOT_SIZE

    def iy(y: float, lo: float = -0.5, hi: float = 1.5) -> float:
        return PLOT_TOP + (hi - y) / (hi - lo) * PLOT_SIZE

    def point_svg(x: float, y: float, cls: int, lo: float = -0.5, hi: float = 1.5) -> str:
        cx, cy = ix(x, lo, hi), iy(y, lo, hi)
        if cls == 0:
            return (
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="{BLUE}" '
                'stroke="#ffffff" stroke-width="1.8"/>'
            )
        return (
            f'<rect x="{cx - 7:.1f}" y="{cy - 7:.1f}" width="14" height="14" '
            f'fill="{AMBER}" stroke="#ffffff" stroke-width="1.8"/>'
        )

    def panel_frame(title: str, xlabel: str = "x₁", ylabel: str = "x₂") -> str:
        frame = (
            f'<rect x="{PLOT_LEFT}" y="{PLOT_TOP}" width="{PLOT_SIZE}" '
            f'height="{PLOT_SIZE}" fill="none" stroke="#94a3b8" stroke-width="1"/>'
        )
        ticks = []
        for v in (0, 1):
            ticks.append(
                f'<text x="{ix(v):.1f}" y="{PLOT_TOP + PLOT_SIZE + 17}" '
                f'font-size="12" fill="#64748b" text-anchor="middle">{v}</text>'
            )
            ticks.append(
                f'<text x="{PLOT_LEFT - 10}" y="{iy(v) + 4:.1f}" '
                f'font-size="12" fill="#64748b" text-anchor="end">{v}</text>'
            )
        labels = (
            f'<text x="{PLOT_LEFT + PLOT_SIZE / 2}" y="{PLOT_TOP + PLOT_SIZE + 35}" '
            f'font-size="13" fill="#334155" text-anchor="middle">{xlabel}</text>'
            f'<text x="15" y="{PLOT_TOP + PLOT_SIZE / 2}" font-size="13" '
            f'fill="#334155" text-anchor="middle" transform="rotate(-90 15 '
            f'{PLOT_TOP + PLOT_SIZE / 2})">{ylabel}</text>'
        )
        title_svg = (
            f'<text x="{PLOT_LEFT + PLOT_SIZE / 2:.1f}" y="17" font-size="13" '
            f'font-weight="600" fill="#334155" text-anchor="middle">{title}</text>'
        )
        return frame + "".join(ticks) + labels + title_svg

    def svg_wrap(inner: str) -> str:
        return (
            f'<svg viewBox="0 0 {VIEW} 330" width="100%" '
            'style="display:block;width:100%;max-width:400px;height:auto;" '
            'xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="0" y="0" width="{VIEW}" height="330" fill="#ffffff"/>'
            + inner
            + "</svg>"
        )

    def sum_line(s: float) -> str:
        # Segment of x1 + x2 = s inside [-0.5, 1.5]^2.
        pts = []
        for x in (-0.5, 1.5):
            y = s - x
            if -0.5 <= y <= 1.5:
                pts.append((x, y))
        for y in (-0.5, 1.5):
            x = s - y
            if -0.5 <= x <= 1.5 and all(abs(x - px) + abs(y - py) > 1e-6 for px, py in pts):
                pts.append((x, y))
        if len(pts) < 2:
            return ""
        (xa, ya), (xb, yb) = pts[0], pts[-1]
        return f'<line x1="{ix(xa):.1f}" y1="{iy(ya):.1f}" x2="{ix(xb):.1f}" y2="{iy(yb):.1f}" '

    def grid_cells(fn, n: int = 24, lo: float = -0.5, hi: float = 1.5) -> str:
        cell = PLOT_SIZE / n
        parts = []
        for i in range(n):
            for j in range(n):
                x = lo + (j + 0.5) * (hi - lo) / n
                y = hi - (i + 0.5) * (hi - lo) / n
                fill = fn(x, y)
                if fill:
                    px = PLOT_LEFT + j * cell
                    py = PLOT_TOP + i * cell
                    parts.append(
                        f'<rect x="{px:.2f}" y="{py:.2f}" width="{cell + 0.3:.2f}" '
                        f'height="{cell + 0.3:.2f}" fill="{fill}"/>'
                    )
        return "".join(parts)

    def data_panel(title: str = "XOR data") -> str:
        inner = panel_frame(title)
        inner += "".join(point_svg(x, y, c) for x, y, c in POINTS)
        return svg_wrap(inner)

    def one_neuron_panel() -> str:
        inner = panel_frame("one neuron: one straight line")
        inner += grid_cells(lambda x, y: "#fef3c7" if x + y > 0.5 else "#dbeafe")
        inner += sum_line(0.5) + 'stroke="#111827" stroke-width="2.4" stroke-linecap="round"/>'
        inner += "".join(point_svg(x, y, c) for x, y, c in POINTS)
        inner += (
            f'<text x="{PLOT_LEFT + PLOT_SIZE - 14}" y="{PLOT_TOP + 22}" font-size="12" '
            f'fill="#111827" text-anchor="end">z = 0</text>'
        )
        return svg_wrap(inner)

    def hidden_lines_panel(title: str = "two hidden boundaries") -> str:
        inner = panel_frame(title)
        inner += grid_cells(
            lambda x, y: "#fef3c7" if 0.5 < x + y < 1.5 else None
        )
        inner += sum_line(0.5) + f'stroke="{BLUE}" stroke-width="2.4" stroke-linecap="round"/>'
        inner += sum_line(1.5) + f'stroke="{AMBER}" stroke-width="2.4" stroke-linecap="round"/>'
        inner += "".join(point_svg(x, y, c) for x, y, c in POINTS)
        return svg_wrap(inner)

    def feature_space_panel() -> str:
        inner = panel_frame("hidden representation (h₁, h₂)", "h₁", "h₂")
        # Shade the region h1 + h2 > 1.5.
        inner += grid_cells(
            lambda h1, h2: "#fef3c7" if h1 + h2 > 1.5 else None,
            n=24,
            lo=0,
            hi=1,
        )
        # Remap the four input points through h1 = [x1+x2 > 0.5], h2 = [x1+x2 < 1.5].
        features = []
        for x, y, c in POINTS:
            s = x + y
            h1 = 1.0 if s > 0.5 else 0.0
            h2 = 1.0 if s < 1.5 else 0.0
            features.append((h1, h2, c, x, y))
        # Line h1 + h2 = 1.5 in the feature square.
        pts = [(0.5, 1.0), (1.0, 0.5)]
        (xa, ya), (xb, yb) = pts
        inner += (
            f'<line x1="{ix(xa, 0, 1):.1f}" y1="{iy(ya, 0, 1):.1f}" '
            f'x2="{ix(xb, 0, 1):.1f}" y2="{iy(yb, 0, 1):.1f}" '
            'stroke="#111827" stroke-width="2.4" stroke-linecap="round"/>'
        )
        for h1, h2, c, x, y in features:
            inner += point_svg(h1, h2, c, 0, 1)
        inner += (
            f'<text x="{ix(1.0, 0, 1) - 8:.1f}" y="{iy(1.0, 0, 1) + 18:.1f}" '
            'font-size="11" fill="#475569" text-anchor="end">two points</text>'
        )
        return svg_wrap(inner)

    def output_regions_panel() -> str:
        inner = panel_frame("output: two regions")
        inner += grid_cells(
            lambda x, y: "#fde68a" if 0.5 < x + y < 1.5 else "#dbeafe"
        )
        inner += sum_line(0.5) + f'stroke="{BLUE}" stroke-width="1.8" stroke-linecap="round"/>'
        inner += sum_line(1.5) + f'stroke="{AMBER}" stroke-width="1.8" stroke-linecap="round"/>'
        inner += "".join(point_svg(x, y, c) for x, y, c in POINTS)
        return svg_wrap(inner)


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
    step = mo.ui.slider(0, 4, value=0, step=1, label="Step", show_value=True)
    mo.hstack([step], justify="start", gap=1.0)


@app.cell
def _(step):
    s = int(step.value)
    captions = [
        "1 / 5 — The XOR data: one class on the diagonal, the other off it.",
        "2 / 5 — One neuron draws one straight line. No line separates XOR.",
        "3 / 5 — Add two hidden units: blue line h₁ = 0, amber line h₂ = 0.",
        "4 / 5 — The hidden units map the points into a new space.",
        "5 / 5 — In the new space, one line separates the two classes.",
    ]

    if s == 0:
        panels = data_panel()
    elif s == 1:
        panels = data_panel() + one_neuron_panel()
    elif s == 2:
        panels = data_panel() + hidden_lines_panel()
    elif s == 3:
        panels = hidden_lines_panel() + feature_space_panel()
    else:
        panels = hidden_lines_panel() + output_regions_panel()

    extra = ""
    if s >= 2:
        extra = (
            "<span style='color:#2563eb'>h₁ = 1[x₁+x₂ &gt; 0.5]</span> &nbsp;·&nbsp; "
            "<span style='color:#b45309'>h₂ = 1[x₁+x₂ &lt; 1.5]</span> &nbsp;·&nbsp; "
            "output = 1[h₁+h₂ &gt; 1.5]"
        )

    mo.Html(
        f"""
        <div style="background:#ffffff;padding:0 4px;">
          <div style="display:flex;align-items:flex-start;justify-content:center;gap:14px;flex-wrap:nowrap;">
            {panels}
          </div>
          <div style="margin-top:2px;text-align:center;font-size:15px;color:#334155;line-height:1.35;">
            <div><strong>{captions[s]}</strong></div>
            {f'<div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;color:#475569;margin-top:2px;">{extra}</div>' if extra else ''}
          </div>
        </div>
        """
    )
    return


if __name__ == "__main__":
    app.run()
