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

# Exercises

**RNNs, Gated Recurrent Units and Long Short-Term Memory**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 7*

---

## Understanding 1 — Attention and sequence-to-sequence

Describe the attention mechanism and explain how it can be used for sequence-to-sequence tasks such as neural machine translation.

Your answer should cover:

- the encoder–decoder setup and the fixed-size bottleneck;
- how the decoder can look back at the encoder states;
- how attention weights are computed and used to form a weighted summary;
- how the model learns soft alignments between source and target positions.

---

## Understanding 2 — Vanishing gradients and gating

Describe the vanishing gradient problem for recurrent neural networks and explain how gated recurrent networks such as LSTMs and GRUs address it.

- Why do gradients vanish (or explode) when propagating through many time steps?
- What role do the gates play?
- How does the cell-state update in an LSTM help information survive over long sequences?
- Why are GRUs smaller and simpler than LSTMs?

---

## Practical 1 — LSTM layer

Complete the forward and backward pass for a single time step of an `LSTMLayer` in NumPy.

- Use the starter code in `layers.py` and run the gradient checks in `problem2.py`.
- A numerically stable `sigmoid` is already provided; you may use `numpy.tanh`.
- Each gate computes a sigmoid-activated candidate and the cell state is updated from the previous cell state and the gate outputs.

**Tasks:**

1. Implement the forward pass for one time step.
2. Implement the backward pass through the same time step.
3. Run all gradient checks and fix any mismatch.

<div class="callout">

This practical uses the LSTM starter code from the provided course material. There is no separate NumPy gradient check in this handbook repository.

</div>

---

## Practical 2 — Character-level text generation

Train and run the LSTM model on the provided text data.

- Use `problem2.py` and choose the dataset by setting `dataset` to `shake` for Shakespeare quotes or `trump` for Donald Trump tweets.
- Train the LSTM on the selected character-level text data.
- Generate new text with the trained model.
- Include a sample of the generated text in your report.
- Discuss the quality of the generated text and how it depends on the training data and sampling settings.

<div class="callout">

The provided exercise bank has no practical exercise on GRUs or attention-based sequence-to-sequence models.

</div>
