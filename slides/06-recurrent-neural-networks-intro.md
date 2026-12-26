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
- The recurrent cell, unrolling and training
- Forward pass, loss and backpropagation through time
- Gradient problems and remedies
- Long short-term memory (LSTM)
- Gated recurrent units (GRU)

---

## Why sequence models?

Many data sources are ordered: text, speech, time series, video and DNA. Order carries information, and sequence lengths vary.

- **Share parameters across time** so one cell works for any sequence length.
- **Maintain a hidden state** that summarises what has been seen.
- **Model temporal dependencies** and predict at every step, at the end, or autoregressively.

Examples include language modelling, translation, speech recognition, captioning and forecasting.

---

## The recurrent neural network cell

- At time *t*, the cell receives input $\mathbf{x}_t$ and the previous hidden state $\mathbf{h}_{t-1}$.
- Shared weights and a nonlinear activation, usually tanh, produce $\mathbf{h}_t$.
- Unrolling copies the same cell and weights at every step; the hidden state is the only path through time.

<figure>
<img src="assets/06/rnn_unrolled.svg" alt="A recurrent cell on the left and the same cell unrolled across three time steps on the right" style="width:90%;height:auto;">
<p class="caption">Unrolling copies the same cell and weights across time. Adapted from <a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">Olah (2015)</a>.</p>
</figure>

---

## Training: teacher forcing

- Feed the true previous token at each step and predict the next token.
- Every position supplies a target, so gradients are better behaved.

<figure>
<img src="assets/06/teacher_forcing.svg" alt="Three unrolled recurrent cells predicting cat, sat and on from the true inputs the, cat and sat" style="width:74%;height:auto;">
<p class="caption">Inputs come from the training data, not from the model's predictions.</p>
</figure>

---

## Generation: feedback mode

- Feed the model's own previous output back as input, one token at a time.
- Errors compound: an early mistake changes the context for later steps.

<figure>
<img src="assets/06/generation.svg" alt="A recurrent cell generates the token the, which becomes the input for the next step, followed by cat and sat" style="width:96%;height:auto;">
<p class="caption">At test time the true target is unavailable: the training–generation mismatch.</p>
</figure>

---

## Forward pass and loss over time

- Each step consumes an input and the previous state; states update from first to last.
- A prediction and loss are computed where a target exists; the total loss is the sum or average of per-step losses.
- Forecasting uses squared error over a window of past values; language modelling uses cross-entropy over next tokens. Cache states for backpropagation.

<figure>
<img src="assets/06/forward_loss.svg" alt="Three unrolled recurrent cells with predictions and per-step losses whose sum is the total loss" style="width:68%;height:auto;">
<p class="caption">The total loss is the sum of the per-step losses.</p>
</figure>

---

## Backpropagation through time

Backpropagation through time (BPTT) applies backpropagation to the unrolled recurrent graph.

- Run the forward pass and cache the hidden states at every step.
- Backpropagate from the final or current loss through the graph.
- Split each step's gradient between the previous state and the shared weights; all steps accumulate in the shared weights.

<figure>
<img src="assets/06/bptt.svg" alt="Unrolled recurrent network with forward arrows in grey and backward gradient arrows in red, accumulating at the shared weights" style="width:64%;height:auto;">
<p class="caption">Forward pass in grey and backward pass in red; every step contributes to the shared-weight gradient.</p>
</figure>

---

## Gradient problems, consequences and clipping

- The backward pass repeatedly multiplies by the recurrent weights and the activation derivative.
- Largest singular value > 1: gradients **explode**. < 1: they **vanish**; sigmoid and tanh derivatives make vanishing worse.
- Long-range dependencies are hard; a memory-bit experiment failed more often at longer memory.
- **Gradient clipping** limits exploding gradients, but not vanishing gradients.

<figure>
<img src="assets/06/gradient_problems.svg" alt="Vanishing gradient shrinks at each backward step; exploding gradient grows at each backward step" style="width:78%;height:auto;">
<p class="caption">Repeated multiplication makes early gradients shrink toward zero or grow without bound.</p>
</figure>

---

## Truncated BPTT

- Split long sequences into fixed-length segments.
- Carry the hidden state forward across segment boundaries.
- Truncate the backward pass inside each segment to bound memory and compute.

<figure>
<img src="assets/06/truncated_bptt.svg" alt="A sequence divided into three segments with hidden state carried forward across boundaries and backward gradients truncated inside each segment" style="width:96%;height:auto;">
<p class="caption">Forward state crosses segment boundaries; backward gradients stop at each boundary.</p>
</figure>

---

## Architectural remedies

- **Skip connections across time** shorten the gradient path.
- **Stacked RNNs** add depth; **bidirectional RNNs** use past and future context.
- **Gates** control what to keep, forget and expose — the next slides.

<figure>
<img src="assets/06/rnn_variants.svg" alt="Schematic panels of a skip connection across time, a stacked RNN and a bidirectional RNN" style="width:84%;height:auto;">
<p class="caption">Structural remedies shorten the gradient path or add capacity across time.</p>
</figure>

---

## Why gates?

A plain RNN updates its whole hidden state at every step, so long dependencies fade or explode.

> “I am from Hamburg. I moved to Norway 14 years ago. My native language is German.”

To predict the last word, the model must keep early information through many updates. A useful memory needs learned control to:

- **keep** useful old information;
- **forget** what is no longer needed;
- **write** new information;
- **expose** only what the current output needs.

---

## Long short-term memory (LSTM)

The LSTM (Hochreiter & Schmidhuber, 1997) separates memory from output:

- **Cell state** $\mathbf{c}_t$: a dedicated memory path through time.
- **Hidden state** $\mathbf{h}_t$: the current output exposed to the next layer.
- Three sigmoid gates: **forget** old memory, **input/update** with a tanh candidate, **output** the exposed content.
- Additive cell-state updates give gradients a more direct path through time.

> **Placeholder — figure:** LSTM cell with cell state, hidden state and forget, input and output gates.

---

## Inside LSTM gates

- Gate values are continuous sigmoids, rarely exactly 0 or 1.
- The forget gate clears or keeps old memory; the input gate writes new content; the output gate decouples stored memory from the current output.

> **Placeholder — figure:** LSTM gate equations and information flow.

---

## Gated recurrent units (GRU)

The GRU (Cho et al., 2014) simplifies the LSTM:

- **Reset gate:** controls how much previous hidden state enters the candidate.
- **Update gate:** merges forget and input; interpolates between old state and new candidate.
- No separate cell state; fewer parameters and less computation (about three quarters of the LSTM's gate-related parameters).
- LSTM and GRU performance is task- and data-dependent; neither is universally better.

> **Placeholder — figure:** GRU cell with reset and update gates.

---

## LSTM costs and extensions

- LSTM has more parameters, memory and compute per step than a plain RNN.
- Training can still be slow, and gates do not guarantee perfect long-term memory.
- The original LSTM mixes memory components, which limits parallel computation; **xLSTM** (Beck et al., 2024) adds exponential gating and a parallelizable memory design.

> **Placeholder — content:** expand on gated variants and modern architectures.

---

## Summary and next lecture

**Key takeaways**

- RNNs share a cell across time and summarise history in a hidden state.
- BPTT accumulates gradients over time; repeated multiplication causes vanishing or exploding gradients.
- Truncated BPTT, clipping and structural variants mitigate these problems.
- LSTM and GRU use gates to control memory over long periods.

**Next:** Lecture 7 — Attention and Transformers.

**Reading:** *Dive into Deep Learning* — [Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html) and [Modern Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-modern/index.html); Olah (2015) — [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (optional).
