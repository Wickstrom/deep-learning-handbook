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
- Gradient problems and architectural remedies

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

## Training vs generation

Recurrent networks can be used in two modes:

**Teacher forcing (training)**

- At each step, feed the true previous target token as input.
- Predict the next target token and compute the loss.
- This lets the network learn from every position in parallel over examples and makes gradients better behaved.
- At test time the true target is not available, creating a training–generation mismatch.

**Generative / feedback mode (inference)**

- Start from a seed or initial state and feed the model's own previous output back as input.
- Generate one token at a time until an end condition is reached.
- Errors can compound: a bad early token changes the context for all later steps.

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

In the forward pass, the hidden state is updated sequentially from the first step to the last:

- Each step consumes an input and the previous hidden state.
- A prediction is produced at each step where a target is available.
- The loss is the sum or average of per-step losses over the sequence.
- Because hidden states depend on earlier computations, the states and inputs must be cached for backpropagation.

For forecasting, for example, the input might be a window of past values, the target a future value, and the per-step squared error is summed over time. The same idea applies to cross-entropy over predicted next tokens.

---

## Backpropagation through time

Backpropagation through time (BPTT) is ordinary backpropagation applied to the unrolled recurrent graph.

- Run the forward pass and cache the hidden states at every step.
- Start from the loss at the final or current step and propagate gradients backward through the sequence.
- At each step, split the gradient into a contribution to the previous hidden state and a contribution to the shared parameters.
- Because the cell's weights are reused, gradients from all time steps are accumulated into the same parameters.
- Backpropagation visits each step once; the cost grows linearly with sequence length, but the gradient path through time is long.

---

## Gradient problems

The backward pass repeatedly multiplies by the recurrent weight matrix and the derivative of the activation:

- If the largest singular value of the recurrent matrix is greater than one, gradients tend to **explode** as they travel back through many steps.
- If it is smaller than one, gradients tend to **vanish**.
- Sigmoid and tanh derivatives are themselves at most one and shrink away from the origin, making vanishing worse.
- A simple experiment trained an RNN to remember one bit of information: success probability dropped exponentially as the required memory length increased.

Consequences: RNNs struggle to learn long-range dependencies. Gradient clipping controls exploding gradients, but does not restore vanishing gradients.

---

## Truncated BPTT and architectural remedies

Practical ways to train recurrent networks on long sequences:

- **Truncated BPTT:** split the sequence into fixed-length segments, carry the hidden state across segments, and truncate the backward pass after a fixed number of steps. This bounds memory and compute.
- **Gradient clipping:** rescale large gradients before each update to prevent explosions.
- **Skip connections across time:** let a state depend on earlier states at a fixed lag, shortening the gradient path.
- **Stacked RNNs:** process the sequence with several recurrent layers, each building features on the previous layer.
- **Bidirectional RNNs:** run one RNN forward and another backward and combine both states so predictions can use past and future context.
- **Gated recurrent units:** design internal gates that preserve information over long periods; covered in Lecture 7.

---

## Summary and next lecture

**Key takeaways**

- RNNs reuse a cell across time and summarise the past in a hidden state.
- Unrolling reveals a deep computational graph with shared weights; training uses teacher forcing, inference uses feedback.
- BPTT propagates gradients backward through the unrolled graph and accumulates shared parameter gradients over time.
- Repeated multiplication leads to exploding or vanishing gradients; vanishing gradients limit long-range memory.
- Truncated BPTT, clipping, skip connections, stacked and bidirectional RNNs are practical remedies; gating is the next step.

**Next:** Lecture 7 — Gated recurrent networks, attention and neural machine translation.

**Reading:** *Dive into Deep Learning* — [Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html) and [Modern Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-modern/index.html).
