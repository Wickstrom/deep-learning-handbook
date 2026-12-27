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
  section pre {
    font-size: 0.74em;
    line-height: 1.3;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 14px;
  }
  section pre code {
    font-size: 1em;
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
  figure { margin: 0; text-align: center; }
  figure img { max-width: 100%; height: auto; }
  .caption {
    font-size: 17px;
    color: #64748b;
    margin-top: 6px;
  }
  .refs {
    position: absolute;
    left: 54px;
    bottom: 14px;
    max-width: 1040px;
    font-size: 14px;
    line-height: 1.3;
    color: #64748b;
  }
  .refs a { color: #2563eb; }
  sup.cite {
    font-size: 0.62em;
    vertical-align: super;
    line-height: 0;
  }
  sup.cite a {
    color: #2563eb;
    font-weight: 700;
    text-decoration: none;
  }
  .cols {
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 34px;
    align-items: center;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
  .callout.warn {
    border-left-color: #d97706;
    background: #fffbeb;
  }
  .callout.good {
    border-left-color: #059669;
    background: #ecfdf5;
  }
  .callout.bad {
    border-left-color: #dc2626;
    background: #fef2f2;
  }
  .callout.muted {
    border-left-color: #6b7280;
    background: #f9fafb;
  }
  section.compact {
    font-size: 21px;
  }
  section.compact h2 {
    font-size: 33px;
  }
  section.compact table {
    font-size: 0.98em;
  }
  section.compact li {
    margin: 0.14em 0;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

<!-- _class: lead -->
<!-- _paginate: false -->

# Recurrent Neural Networks, LSTM and GRU

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 6 · 5 February*

Kristoffer Wickstrøm

---

## Lecture outline

- Why sequence models?
- RNNs, training and BPTT
- Gradient problems and remedies
- LSTM and GRU

---

## Why sequence models?

Many data sources are ordered: text, speech, time series, video and DNA. A sequence model should:

- **share parameters across time**,
- **maintain a hidden state**, and
- **model temporal dependencies**.

Examples: language modelling, translation, speech recognition, captioning, forecasting.

---

## The recurrent neural network cell

- Combine input $\mathbf{x}_t$ and previous state $\mathbf{h}_{t-1}$.
- Shared weights and tanh produce $\mathbf{h}_t$.<sup class="cite"><a href="https://doi.org/10.1207/s15516709cog1402_1">1</a></sup>
- Unrolling repeats the cell over time.<sup class="cite"><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">2</a></sup>

<figure>
<img src="assets/06/rnn_unrolled.svg" alt="A recurrent cell on the left and the same cell unrolled across three time steps on the right" style="width:90%;height:auto;">
</figure>

<div class="refs"><a href="https://doi.org/10.1207/s15516709cog1402_1">[1]</a> Elman (1990). Finding Structure in Time.<br><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">[2]</a> Olah (2015). Understanding LSTM Networks (figure adapted).</div>

---

## Training: teacher forcing

- Feed the true previous token.
- Predict the next token.

<figure>
<img src="assets/06/teacher_forcing.svg" alt="Three unrolled recurrent cells predicting cat, sat and on from the true inputs the, cat and sat" style="width:84%;height:auto;">
</figure>

---

## Generation: feedback mode

- Feed the previous output back as input.
- Generate one token at a time; errors compound.

<figure>
<img src="assets/06/generation.svg" alt="A recurrent cell generates the token the, which becomes the input for the next step, followed by cat and sat" style="width:96%;height:auto;">
</figure>

---

## Forward pass and loss

- Compute prediction and loss where a target exists.
- Sum or average per-step losses.

<figure>
<img src="assets/06/forward_loss.svg" alt="Three unrolled recurrent cells with predictions and per-step losses whose sum is the total loss" style="width:76%;height:auto;">
</figure>

---

## Backpropagation through time

- Run forward and cache hidden states.
- Backpropagate from the loss through the graph.
- Accumulate gradients in shared weights.

<figure>
<img src="assets/06/bptt.svg" alt="Unrolled recurrent network with forward arrows in grey and backward gradient arrows in red, accumulating at the shared weights" style="width:76%;height:auto;">
</figure>

---

## Gradient problems and clipping

- Repeated multiplication: largest singular value > 1 **explodes**, < 1 **vanishes**.
- Sigmoid and tanh derivatives worsen vanishing.
- **Gradient clipping** limits exploding gradients, not vanishing.

<figure>
<img src="assets/06/gradient_problems.svg" alt="Vanishing gradient shrinks at each backward step; exploding gradient grows at each backward step" style="width:84%;height:auto;">
</figure>

---

## Truncated BPTT

- Split sequences into fixed-length segments.
- Carry the hidden state across segments.
- Backpropagate inside each segment only.

<figure>
<img src="assets/06/truncated_bptt.svg" alt="A sequence divided into three segments with hidden state carried forward across boundaries and backward gradients truncated inside each segment" style="width:96%;height:auto;">
</figure>

---

## Architectural remedies

- **Skip connections** shorten the gradient path.
- **Stacked RNNs** add depth.
- **Bidirectional RNNs** use past and future context.

<figure>
<img src="assets/06/rnn_variants.svg" alt="Schematic panels of a skip connection across time, a stacked RNN and a bidirectional RNN" style="width:84%;height:auto;">
</figure>

---

## Why gates?

Long dependencies fade or explode.

> “I am from Hamburg. I moved to Norway 14 years ago. My native language is German.”

To predict the last word, a model needs learned control to:

- **keep**,
- **forget**,
- **write**,
- **expose**.

---

## Long short-term memory (LSTM)

LSTM<sup class="cite"><a href="https://doi.org/10.1162/neco.1997.9.8.1735">3</a></sup>:

- **Cell state** $\mathbf{c}_t$: long-term memory.
- **Hidden state** $\mathbf{h}_t$: current output.
- Three sigmoid gates: **forget**, **input**, **output**.
- Additive updates ease gradient flow.

> **Placeholder — figure:** LSTM cell.

<div class="refs"><a href="https://doi.org/10.1162/neco.1997.9.8.1735">[3]</a> Hochreiter & Schmidhuber (1997). Long Short-Term Memory.</div>

---

## Inside LSTM gates

- Gates are continuous sigmoids.
- **Forget** old memory · **input** new content · **output** exposed state.

> **Placeholder — figure:** LSTM gate equations.

---

## Gated recurrent units (GRU)

GRU<sup class="cite"><a href="https://arxiv.org/abs/1406.1078">4</a></sup>:

- **Reset gate:** previous-state contribution.
- **Update gate:** blends old state and candidate.
- No separate cell state; fewer parameters than LSTM.
- Performance is task-dependent.

> **Placeholder — figure:** GRU cell.

<div class="refs"><a href="https://arxiv.org/abs/1406.1078">[4]</a> Cho et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.</div>

---

## LSTM costs and extensions

- More parameters, memory and compute than a plain RNN.
- Gates do not guarantee long-term memory.
- **xLSTM**<sup class="cite"><a href="https://arxiv.org/abs/2405.04517">5</a></sup>: exponential gating and parallel memory.

> **Placeholder — content:** gated variants.

<div class="refs"><a href="https://arxiv.org/abs/2405.04517">[5]</a> Beck et al. (2024). xLSTM: Extended Long Short-Term Memory.</div>

---

## Summary and next lecture

**Key takeaways**

- RNNs share weights across time and keep a hidden state.
- BPTT gradients vanish or explode.
- Gates control memory: LSTM and GRU.

**Next:** Lecture 7 — Attention and Transformers.

<div class="refs">Reading: <a href="https://d2l.ai/chapter_recurrent-neural-networks/index.html">Dive into Deep Learning — Recurrent Neural Networks</a>; <a href="https://d2l.ai/chapter_recurrent-modern/index.html">Modern Recurrent Neural Networks</a>.</div>
