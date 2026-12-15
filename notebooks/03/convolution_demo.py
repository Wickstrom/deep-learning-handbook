# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
# ]
# ///
#
# Interactive convolution demo for Lecture 3: Convolutional Neural Networks.
#
# A single-page Marimo app embedded in the Marp slide with an iframe:
#
#     uv run marimo edit notebooks/03/convolution_demo.py
#
#     uv run marimo export html-wasm notebooks/03/convolution_demo.py \
#         -o build/03/cnn/demos/convolution --mode run --no-show-code

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


with app.setup:
    import marimo as mo

    # A 7×7 input with a bright vertical line of random values in the middle.
    INPUT = [
        [0, 0, 0, 4, 0, 0, 0],
        [0, 0, 0, 8, 0, 0, 0],
        [0, 0, 0, 3, 0, 0, 0],
        [0, 0, 0, 9, 0, 0, 0],
        [0, 0, 0, 2, 0, 0, 0],
        [0, 0, 0, 7, 0, 0, 0],
        [0, 0, 0, 5, 0, 0, 0],
    ]

    # Vertical edge detector (Prewitt-style, dark-to-bright response).
    KERNEL = [
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1],
    ]

    CELL = (
        '<div style="width:36px;height:36px;display:flex;align-items:center;'
        "justify-content:center;border-radius:5px;font-weight:700;"
        "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        "font-size:14px;box-sizing:border-box;border:2px solid {border};"
        'background:{bg};color:#0f172a;">{value}</div>'
    )

    PANEL_LABEL = (
        "font-size:12px;font-weight:600;color:#64748b;letter-spacing:0.04em;"
        "text-transform:uppercase;margin-bottom:6px;"
    )

    def grid_html(matrix, backgrounds, borders):
        """Render a matrix as a CSS grid of cells."""
        rows = []
        for i, values in enumerate(matrix):
            cells = "".join(
                CELL.format(
                    border=borders[i][j],
                    bg=backgrounds[i][j],
                    value=values[j],
                )
                for j in range(len(values))
            )
            rows.append(f'<div style="display:flex;gap:4px;">{cells}</div>')
        return (
            '<div style="display:flex;flex-direction:column;gap:4px;">'
            + "".join(rows)
            + "</div>"
        )


@app.cell
def _(mo):
    row = mo.ui.slider(0, 4, value=0, label="Filter row", show_value=True)
    col = mo.ui.slider(0, 4, value=0, label="Filter column", show_value=True)
    mo.hstack([row, col], justify="start", gap=1.5)
    return col, row


@app.cell
def _(col, row):
    r, c = int(row.value), int(col.value)
    n = len(INPUT)
    out_n = n - 2

    output = [
        [
            sum(
                INPUT[r0 + i][c0 + j] * KERNEL[i][j]
                for i in range(3)
                for j in range(3)
            )
            for c0 in range(out_n)
        ]
        for r0 in range(out_n)
    ]

    input_bg, input_border = [], []
    for i in range(n):
        bg_row, border_row = [], []
        for j in range(n):
            inside = r <= i < r + 3 and c <= j < c + 3
            bg_row.append("#dbeafe" if inside else "#f8fafc")
            border_row.append("#2563eb" if inside else "#e2e8f0")
        input_bg.append(bg_row)
        input_border.append(border_row)

    kernel_bg = [["#ecfdf5" for _ in range(3)] for _ in range(3)]
    kernel_border = [["#a7f3d0" for _ in range(3)] for _ in range(3)]

    # Only reveal the output cell for the current filter position; the rest
    # of the feature map stays empty until the filter is moved there.
    shown_output = [
        [output[i][j] if (i == r and j == c) else "" for j in range(out_n)]
        for i in range(out_n)
    ]

    output_bg, output_border = [], []
    for i in range(out_n):
        bg_row, border_row = [], []
        for j in range(out_n):
            active = i == r and j == c
            bg_row.append("#fef3c7" if active else "#f8fafc")
            border_row.append("#d97706" if active else "#e2e8f0")
        output_bg.append(bg_row)
        output_border.append(border_row)

    terms = " + ".join(
        f"{INPUT[r + i][c + j]}·({KERNEL[i][j]})"
        for i in range(3)
        for j in range(3)
    )

    mo.Html(
        f"""
        <div style="display:flex;align-items:flex-start;justify-content:center;gap:14px;margin-top:4px;">
          <div style="text-align:center;">
            <div style="{PANEL_LABEL}">Input (7×7)</div>
            {grid_html(INPUT, input_bg, input_border)}
          </div>
          <div style="font-size:22px;color:#64748b;padding-top:54px;">∗</div>
          <div style="text-align:center;">
            <div style="{PANEL_LABEL}">Edge filter (3×3)</div>
            {grid_html(KERNEL, kernel_bg, kernel_border)}
          </div>
          <div style="font-size:22px;color:#64748b;padding-top:54px;">=</div>
          <div style="text-align:center;">
            <div style="{PANEL_LABEL}">Output (5×5)</div>
            {grid_html(shown_output, output_bg, output_border)}
          </div>
        </div>
        <div style="margin-top:10px;text-align:center;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:#475569;">
          output[{r},{c}] = {terms} =
          <strong style="color:#b45309;">{output[r][c]}</strong>
        </div>
        """
    )
    return
