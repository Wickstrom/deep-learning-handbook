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

# Introduction to Recurrent Neural Networks

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 6 · 5 February*

Kristoffer Wickstrøm

---

## Lecture outline

- Why sequences need a different model
- The recurrent cell and unrolling
- Training: teacher forcing and generation
- Applications of recurrent networks
- Forward pass, loss and backpropagation through time
- Gradient problems, truncated BPTT and architectural remedies

---

## Why sequence models?

Many data sources are ordered: text, speech, time series, video and DNA. Order carries information, and the length of the input or output can vary.

A feedforward network expects a fixed-size input and treats all input coordinates independently. For sequences we want a model that:

- **shares parameters across time steps**, so it can generalise to different sequence lengths;
- **maintains a hidden state**, a summary of what has been seen so far;
- **models temporal dependencies**, where the current output may depend on inputs from many steps ago;
- can produce an output at every step, at the end of the sequence, or generate a sequence autoregressively.

---

## The recurrent neural network cell

- At time *t*, the cell receives the current input and the hidden state from the previous step.
- It combines them with shared weight matrices and a nonlinear activation, usually tanh.
- The resulting hidden state is passed to the next time step and can also drive an output or prediction.

<figure>
<img src="assets/06/rnn_unrolled.svg" alt="A recurrent cell on the left and the same cell unrolled across three time steps on the right" style="width:94%;height:auto;">
<p class="caption">Unrolling copies the same cell and weights across time; the hidden state is the only path from earlier steps to later steps. Adapted from <a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">Olah (2015)</a>.</p>
</figure>

---

## Relation to convolutional networks

Both CNNs and RNNs exploit structure by sharing parameters, but along different axes:

- A **CNN** shares filters across **space**. Local receptive fields capture spatial patterns such as edges and objects, and convolution is translation equivariant.
- An **RNN** shares weights across **time**. The same cell processes every step, capturing temporal patterns, order and state.
- Parameter sharing dramatically reduces the number of parameters compared with a fully connected model over all positions or steps.
- The two ideas are complementary: a CNN can encode an image to features, and an RNN can decode those features into a caption or answer.

---

## Training: teacher forcing

- At each step, feed the true previous target token as input.
- Predict the next target token and compute the loss at that step.
- The network learns from every position in parallel over examples, and gradients are better behaved.

<figure>
<img src="assets/06/teacher_forcing.svg" alt="Three unrolled recurrent cells predicting cat, sat and on from the true inputs the, cat and sat" style="width:74%;height:auto;">
<p class="caption">In teacher forcing, the inputs come from the true tokens in the data, not from the model's predictions.</p>
</figure>

---

## Generation: feedback mode

- Start from a seed or initial state and feed the model's own previous output back as input.
- Generate one token at a time until an end condition is reached.
- Errors can compound: a bad early token changes the context for all later steps.

<figure>
<img src="assets/06/generation.svg" alt="A recurrent cell generates the token the, which becomes the input for the next step, followed by cat and sat" style="width:96%;height:auto;">
<p class="caption">At test time the true target is not available, creating a training–generation mismatch. Each generated token becomes the next input.</p>
</figure>

---

## Applications

| Application | Input | Output |
|---|---|---|
| Language modelling | Previous words or characters | Probability of the next token |
| Machine translation | Source sentence | Target sentence |
| Speech recognition | Audio frames | Phonemes or text |
| Image captioning | CNN image features | Caption words |
| Visual question answering | Image + question | Answer |
| Time-series forecasting | Past measurements | Future values |

The same recurrent machinery is used across modalities. In translation, an encoder RNN reads the source and a decoder RNN generates the target; in captioning and VQA, a CNN provides features that condition the RNN.

---

## Forward pass and loss over time

- States update sequentially: each step consumes an input and the previous hidden state.
- A prediction and loss are computed where a target exists; the total loss sums the per-step losses.
- Use squared error for forecasting or cross-entropy over next tokens for language modelling; cache states and inputs for backpropagation.

<figure>
<img src="assets/06/forward_loss.svg" alt="Three unrolled recurrent cells with predictions and per-step losses whose sum is the total loss" style="width:68%;height:auto;">
<p class="caption">The forward pass produces a prediction and a loss at every step; the total loss is the sum of the per-step losses.</p>
</figure>

---

## Backpropagation through time

Backpropagation through time (BPTT) is ordinary backpropagation applied to the unrolled recurrent graph.

- Run the forward pass and cache the hidden states at every step.
- Starting from the loss, propagate gradients backward through the unrolled graph.
- At each step, split the gradient between the previous hidden state and the shared parameters.
- Gradients from all steps accumulate in the shared weights; cost grows linearly with sequence length, but the gradient path is long.

<figure>
<img src="assets/06/bptt.svg" alt="Unrolled recurrent network with forward arrows in grey and backward gradient arrows in red, accumulating at the shared weights" style="width:64%;height:auto;">
<p class="caption">Forward pass in grey and backward pass in red. Every time step contributes to the gradient of the shared weights.</p>
</figure>

---

## Gradient problems

- The backward pass repeatedly multiplies by the recurrent weight matrix and the derivative of the activation.
- If the largest singular value of the recurrent matrix is greater than one, gradients tend to **explode** as they travel back through many steps.
- If it is smaller than one, gradients tend to **vanish**; sigmoid and tanh derivatives are at most one and shrink away from the origin, making vanishing worse.

<figure>
<img src="assets/06/gradient_problems.svg" alt="Vanishing gradient shrinks at each backward step; exploding gradient grows at each backward step" style="width:92%;height:auto;">
<p class="caption">Repeated multiplication makes early gradients shrink toward zero or grow without bound.</p>
</figure>

---

## Consequences and gradient clipping

- **Long-range dependencies are hard:** RNNs struggle to learn dependencies that span many time steps.
- **Memory experiment:** a simple RNN trained to remember one bit of information succeeded less often as the required memory length increased; success probability dropped exponentially.
- **Gradient clipping:** rescale large gradients before each update to control exploding gradients, but clipping does not restore vanishing gradients.

---

## Truncated BPTT

- Split the sequence into fixed-length segments.
- Carry the hidden state forward across segment boundaries.
- Truncate the backward pass after a fixed number of steps inside each segment.
- This bounds memory and compute for long sequences.

<figure>
<img src="assets/06/truncated_bptt.svg" alt="A sequence divided into three segments with hidden state carried forward across boundaries and backward gradients truncated inside each segment" style="width:96%;height:auto;">
<p class="caption">The forward pass carries the hidden state across segment boundaries; the backward pass stops at each boundary.</p>
</figure>

---

## Architectural remedies

- **Skip connections across time:** depend on earlier states at a fixed lag, shortening the gradient path.
- **Stacked RNNs:** several recurrent layers, each building features on the previous layer.
- **Bidirectional RNNs:** combine a forward and a backward RNN to use past and future context.
- **Gated recurrent units:** internal gates preserve information over long periods (Lecture 7).

<figure>
<img src="assets/06/rnn_variants.svg" alt="Schematic panels of a skip connection across time, a stacked RNN and a bidirectional RNN" style="width:84%;height:auto;">
<p class="caption">Structural remedies shorten the gradient path or give the model more capacity across time.</p>
</figure>

---

## Summary and next lecture

**Key takeaways**

- RNNs reuse a cell across time and summarise the past in a hidden state.
- Unrolling reveals a deep computational graph with shared weights; training uses teacher forcing, inference uses feedback.
- BPTT propagates gradients backward through the unrolled graph and accumulates shared parameter gradients over time.
- Repeated multiplication leads to exploding or vanishing gradients; vanishing gradients limit long-range memory.
- Truncated BPTT, clipping, skip connections, stacked and bidirectional RNNs are practical remedies; gating is the next step.

**Next:** Lecture 7 — Gated recurrent networks, attention and neural machine translation.

**Reading:** *Dive into Deep Learning* — [Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html) and [Modern Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-modern/index.html); Olah (2015) — [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (optional).
