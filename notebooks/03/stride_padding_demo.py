# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
# ]
# ///
#
# Interactive stride / padding / filter-size demo for Lecture 3.
#
# A single-page Marimo app embedded in the Marp slide with an iframe:
#
#     uv run marimo edit notebooks/03/stride_padding_demo.py
#
#     uv run marimo export html-wasm notebooks/03/stride_padding_demo.py \
#         -o build/03/cnn/demos/stride_padding --mode run --no-show-code

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


with app.setup:
    import marimo as mo

    INPUT = [
        [1, 2, 3, 1, 2, 3, 1],
        [2, 3, 1, 2, 3, 1, 2],
        [3, 1, 2, 3, 1, 2, 3],
        [1, 2, 3, 1, 2, 3, 1],
        [2, 3, 1, 2, 3, 1, 2],
        [3, 1, 2, 3, 1, 2, 3],
        [1, 2, 3, 1, 2, 3, 1],
    ]

    CELL = (
        '<div style="width:24px;height:24px;display:flex;align-items:center;'
        "justify-content:center;border-radius:4px;font-weight:700;"
        "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        "font-size:11px;box-sizing:border-box;border:2px {style} {border};"
        'background:{bg};color:{color};">{value}</div>'
    )

    PANEL_LABEL = (
        "font-size:12px;font-weight:600;color:#64748b;letter-spacing:0.04em;"
        "text-transform:uppercase;margin-bottom:6px;"
    )

    def grid_html(matrix, backgrounds, borders, colors, styles=None, gap=3):
        """Render a matrix as a CSS grid of cells."""
        rows = []
        for i, values in enumerate(matrix):
            cells = []
            for j in range(len(values)):
                style = "solid" if styles is None else styles[i][j]
                cells.append(
                    CELL.format(
                        style=style,
                        border=borders[i][j],
                        bg=backgrounds[i][j],
                        color=colors[i][j],
                        value=values[j],
                    )
                )
            rows.append(
                f'<div style="display:flex;gap:{gap}px;">{"".join(cells)}</div>'
            )
        return (
            f'<div style="display:flex;flex-direction:column;gap:{gap}px;">'
            + "".join(rows)
            + "</div>"
        )


@app.cell
def _(mo):
    k_slider = mo.ui.slider(2, 5, value=3, label="Filter size k", show_value=True)
    p_slider = mo.ui.slider(0, 2, value=0, label="Padding p", show_value=True)
    s_slider = mo.ui.slider(1, 3, value=1, label="Stride s", show_value=True)
    mo.hstack([k_slider, p_slider, s_slider], justify="start", gap=1.2)
    return k_slider, p_slider, s_slider


@app.cell
def _(k_slider, p_slider, s_slider):
    k = int(k_slider.value)
    p = int(p_slider.value)
    s = int(s_slider.value)
    n = len(INPUT)
    padded_n = n + 2 * p
    out_n = (padded_n - k) // s + 1

    padded = [[0] * padded_n for _ in range(padded_n)]
    for i in range(n):
        for j in range(n):
            padded[p + i][p + j] = INPUT[i][j]

    input_bg, input_border, input_color, input_style = [], [], [], []
    for i in range(padded_n):
        bg_row, border_row, color_row, style_row = [], [], [], []
        for j in range(padded_n):
            is_padding = i < p or i >= p + n or j < p or j >= p + n
            in_footprint = i < k and j < k
            if in_footprint:
                bg_row.append("#dcfce7")
                border_row.append("#16a34a")
            elif is_padding:
                bg_row.append("#ffffff")
                border_row.append("#cbd5e1")
            else:
                bg_row.append("#f8fafc")
                border_row.append("#e2e8f0")
            color_row.append("#94a3b8" if is_padding else "#0f172a")
            style_row.append("dashed" if is_padding else "solid")
        input_bg.append(bg_row)
        input_border.append(border_row)
        input_color.append(color_row)
        input_style.append(style_row)

    kernel = [[1] * k for _ in range(k)]
    kernel_bg = [["#ecfdf5"] * k for _ in range(k)]
    kernel_border = [["#86efac"] * k for _ in range(k)]
    kernel_color = [["#047857"] * k for _ in range(k)]

    # Output shape for the current configuration. The active top-left cell
    # shows the response for the filter placed at the top-left corner.
    out_val = sum(padded[i][j] for i in range(k) for j in range(k))
    shown_output = [
        [
            out_val if (i == 0 and j == 0) else "·"
            for j in range(out_n)
        ]
        for i in range(out_n)
    ]
    output_bg, output_border, output_color = [], [], []
    for i in range(out_n):
        bg_row, border_row, color_row = [], [], []
        for j in range(out_n):
            active = i == 0 and j == 0
            bg_row.append("#fef3c7" if active else "#f8fafc")
            border_row.append("#d97706" if active else "#e2e8f0")
            color_row.append("#b45309" if active else "#cbd5e1")
        output_bg.append(bg_row)
        output_border.append(border_row)
        output_color.append(color_row)

    mo.Html(
        f"""
        <div style="display:flex;align-items:flex-start;justify-content:center;gap:12px;margin-top:4px;">
          <div style="text-align:center;">
            <div style="{PANEL_LABEL}">Input + padding ({padded_n}×{padded_n})</div>
            {grid_html(padded, input_bg, input_border, input_color, input_style)}
          </div>
          <div style="font-size:20px;color:#64748b;padding-top:50px;">∗</div>
          <div style="text-align:center;">
            <div style="{PANEL_LABEL}">Filter ({k}×{k})</div>
            {grid_html(kernel, kernel_bg, kernel_border, kernel_color)}
          </div>
          <div style="font-size:20px;color:#64748b;padding-top:50px;">=</div>
          <div style="text-align:center;">
            <div style="{PANEL_LABEL}">Output ({out_n}×{out_n})</div>
            {grid_html(shown_output, output_bg, output_border, output_color)}
          </div>
        </div>
        <div style="margin-top:8px;text-align:center;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:#475569;">
          output size = ⌊({n} + 2·{p} − {k}) / {s}⌋ + 1 = <strong style="color:#b45309;">{out_n} × {out_n}</strong>
          <span style="color:#94a3b8;">&nbsp;·&nbsp; dashed cells = zero padding</span>
        </div>
        """
    )
    return
