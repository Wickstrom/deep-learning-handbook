---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
style: |
  section {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 25px;
    line-height: 1.36;
    color: #0f172a;
    padding: 34px 54px 44px;
  }
  section h1 {
    font-size: 54px;
    color: #0f172a;
    margin-bottom: 12px;
  }
  section h2 {
    font-size: 38px;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 12px 0;
    padding-bottom: 6px;
    border-bottom: 3px solid #2563eb;
    display: inline-block;
  }
  section p {
    margin: 0.32em 0;
  }
  section ul, section ol {
    margin: 0.3em 0 0.3em 1.05em;
  }
  section li {
    margin: 0.24em 0;
  }
  section strong {
    color: #0f172a;
  }
  section a {
    color: #2563eb;
    text-decoration: none;
  }
  section code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.88em;
  }
  section .katex-display {
    font-size: 1.12em;
    margin: 0.5em 0;
  }
  section blockquote {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 12px 18px;
    margin: 0.5em 0;
    border-radius: 0 8px 8px 0;
    font-size: 1.02em;
  }
  section table {
    margin: 0.45em auto;
    border-collapse: collapse;
    font-size: 1.05em;
  }
  section th, section td {
    padding: 4px 20px;
  }
  section::after {
    color: #94a3b8;
    font-size: 14px;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
---


<!-- _class: lead -->
<!-- _paginate: false -->

# Practical exercises

**Recurrent Neural Networks, LSTM and GRU**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 6*

---

## Practical 1 — LSTM layer: forward pass

Implement the forward pass for **one time step** of an LSTM layer in NumPy. For input $\mathbf{x}_t$, previous hidden state $\mathbf{h}_{t-1}$ and previous cell state $\mathbf{c}_{t-1}$:

$$\begin{aligned}
\mathbf{f}_t &= \sigma(\mathbf{W}_f[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_f) &
\mathbf{i}_t &= \sigma(\mathbf{W}_i[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_i) \\
\mathbf{o}_t &= \sigma(\mathbf{W}_o[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_o) &
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_c[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_c) \\
\mathbf{c}_t &= \mathbf{f}_t\odot\mathbf{c}_{t-1} + \mathbf{i}_t\odot\tilde{\mathbf{c}}_t, &
\mathbf{h}_t &= \mathbf{o}_t\odot\tanh(\mathbf{c}_t).
\end{aligned}$$

- In the starter code, `wx`, `wh` and `b` concatenate the four gate projections; split them into the four gates.
- A numerically stable sigmoid is provided. NumPy's `tanh` is allowed.
- Store the activations needed for the backward pass in `cache`.

---

## Practical 1 — LSTM layer: backward pass

**Tasks:**

1. Implement the forward pass in `forward_step(x, h, c)`.
2. Implement the backward pass for the same time step.
3. Verify the backward pass with gradient checks. A relative error below `1e-6` indicates a correct gradient.
4. Fix any mismatch before training the full model.

<div class="callout">

The exercise bank does not include a separate practical for vanilla RNNs or GRUs. This LSTM exercise and the next are the recurrent-network practicals from the bank.

</div>

---

## Practical 2 — Character-level text generation

Train the LSTM model on character-level text and generate new text.

- Dataset: choose **Shakespeare quotes** (`shake`) or **tweets** (`trump`) by setting the `dataset` variable.
- Train the LSTM on the selected text data.
- Generate text with the trained model and include a sample of the generated text in your report.
- Discuss the quality of the generated text and how it depends on the training data and sampling settings.

<div class="callout">

The LSTM starter code and text data from the old exercise are distributed with the course exercise material; they are not part of this handbook repository.

</div>
