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

# Recurrent Neural Networks, LSTM and GRU

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 6 · 5 February*

Kristoffer Wickstrøm

---

## Lecture outline

- Why sequence models?
- RNNs: cell, unrolling and relation to CNNs
- Applications and word embeddings
- Forward pass, loss and time-series example
- Backpropagation through time and gradient problems
- Truncated BPTT and architectural remedies
- Gates: LSTM, GRU and xLSTM

---

## Why sequence models?

Many data sources are ordered: **text, speech, time series, video and DNA**. A sequence model should:

- **share parameters across time**,
- **maintain a hidden state**, and
- **model temporal dependencies**.

Examples: language modelling, machine translation, speech recognition, image captioning, visual question answering and forecasting.

---

## The recurrent neural network cell

- Combine input $\mathbf{x}_t$ and previous state $\mathbf{h}_{t-1}$.
- Shared weights and tanh produce $\mathbf{h}_t$.<sup class="cite"><a href="https://doi.org/10.1207/s15516709cog1402_1">1</a></sup>
- Unrolling repeats the same cell over time.<sup class="cite"><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">2</a></sup>

<figure>
<img src="assets/06/rnn_unrolled.svg" alt="A recurrent cell on the left and the same cell unrolled across three time steps on the right" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://doi.org/10.1207/s15516709cog1402_1">[1]</a> Elman (1990). Finding Structure in Time.<br><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">[2]</a> Olah (2015). Understanding LSTM Networks.</div>

---

## Cell update and matrix dimensions

- $\mathbf{W}_{hh}$ mixes the previous state; $\mathbf{W}_{xh}$ mixes the input.
- Tanh produces the new hidden state.

<figure>
<img src="assets/06/rnn_cell_math.svg" alt="RNN cell: previous state times W_hh plus input times W_xh, passed through tanh to produce h_t, with matrix dimensions for batch size N" style="width:92%;height:auto;">
</figure>

$$\mathbf{h}_t = \tanh\left(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t\right)$$

---

## Advantages of RNNs

- Generalise to **variable-length** inputs and outputs.
- Incorporate **sequential information** and temporal dependencies.
- Maintain a (vanishing) **memory** of past inputs.
- **Fewer parameters** than a feed-forward network of the same width, because weights are shared across time.

---

## Relation to CNNs

- A CNN shares parameters across **space**: a local filter slides over an image.
- An RNN shares parameters across **time**: the same cell is reused at every step.

<figure>
<img src="assets/06/cnn_vs_rnn.svg" alt="Left: a convolutional filter slides over an image grid. Right: the same RNN cell is reused over four time steps" style="width:88%;height:auto;">
</figure>

---

## Training: teacher forcing

- Feed the **true previous token** at each step.
- Predict the next token; the target is shifted by one position.

<figure>
<img src="assets/06/teacher_forcing.svg" alt="Three unrolled recurrent cells predicting cat, sat and on from the true inputs the, cat and sat" style="width:82%;height:auto;">
</figure>

---

## Generation: feedback mode

- Feed the previous **output** back as the next input.
- Generate one token at a time; errors compound.

<figure>
<img src="assets/06/generation.svg" alt="A recurrent cell generates the token the, which becomes the input for the next step, followed by cat and sat" style="width:94%;height:auto;">
</figure>

---

## Applications of recurrent networks

Six application areas where sequences dominate:

<figure>
<img src="assets/06/rnn_applications.svg" alt="Six application panels: language modelling, machine translation, speech recognition, image captioning, visual question answering and time-series forecasting" style="width:88%;height:auto;">
</figure>

---

## Application 1: natural language processing

- Predict the probability of the **next word** (or character); input and output are one-hot vectors over a vocabulary.
- Character-level RNNs learn spelling, punctuation and structure from raw text.
- Examples from Karpathy's experiments:<sup class="cite"><a href="http://karpathy.github.io/2015/05/21/rnn-effectiveness/">7</a></sup>
  - Shakespeare: 3-layer RNN, 512 nodes per layer, a few hours of training.
  - Wikipedia subset: LSTM.
  - LaTeX source of a book and the Linux kernel: multilayer LSTM.
- Text generation samples from the predicted distribution and feeds the sample back.

<div class="refs"><a href="http://karpathy.github.io/2015/05/21/rnn-effectiveness/">[7]</a> Karpathy (2015). The Unreasonable Effectiveness of Recurrent Neural Networks.</div>

---

## Word embeddings

- Represent each word as a **one-hot** vector in a vocabulary of size $V$.
- Multiply the $N \times V$ one-hot matrix by a learnable $V \times E$ embedding matrix.
- The result is an $N \times E$ matrix: each token ID becomes a dense vector.

<figure>
<img src="assets/06/word_embedding.svg" alt="One-hot input matrix N by V multiplied by embedding weight matrix V by E gives word embeddings N by E" style="width:88%;height:auto;">
</figure>

---

## Application 2: machine translation

- Train an **encoder–decoder** pair of RNNs.<sup class="cite"><a href="https://arxiv.org/abs/1409.3215">11</a></sup>
- The encoder RNN reads the source sequence.
- The decoder RNN is conditioned on the encoder output and generates the target sequence.
- Used in large-scale translation systems; attention improves the fixed-vector bottleneck (Lecture 7).

<div class="refs"><a href="https://arxiv.org/abs/1409.3215">[11]</a> Sutskever, Vinyals &amp; Le (2014). Sequence to Sequence Learning with Neural Networks.</div>

---

## Application 3: speech recognition

- Map **acoustic signals** to phonetic segments or text.
- An end-to-end RNN can consume the audio sequence directly and emit characters or words.<sup class="cite"><a href="https://proceedings.mlr.press/v32/graves14.html">8</a></sup>

<div class="callout">
Audio frames are a sequence; the RNN's hidden state summarises the acoustic context needed for the next output symbol.
</div>

<div class="refs"><a href="https://proceedings.mlr.press/v32/graves14.html">[8]</a> Graves &amp; Jaitly (2014). Towards End-to-End Speech Recognition with Recurrent Neural Networks.</div>

---

## Application 4: image caption generation

- Train a **CNN and RNN jointly**.<sup class="cite"><a href="https://arxiv.org/abs/1411.4555">9</a></sup>
- The CNN encodes the image into features; the RNN generates a caption word by word.
- Attention lets the decoder focus on image regions (Lecture 7).

<div class="refs"><a href="https://arxiv.org/abs/1411.4555">[9]</a> Vinyals et al. (2015). Show and Tell: A Neural Image Caption Generator.</div>

---

## Application 5: visual question answering

- Train a **CNN and RNN jointly** on an image and a question.<sup class="cite"><a href="https://arxiv.org/abs/1505.00468">10</a></sup>
- The question is encoded with word embeddings and an RNN; the image is encoded with a CNN.
- Combine the two representations and predict an answer (classifier or generator).
- Example from the VQA dataset: *"What is the mustache made of?"* → *"bananas"*.

<div class="refs"><a href="https://arxiv.org/abs/1505.00468">[10]</a> Antol et al. (2015). VQA: Visual Question Answering.</div>

---

## Application 6: time-series prediction

- Forecast future values from past observations.
- Applications: weather, electricity load, telephonic traffic, finance.

<figure>
<img src="assets/06/time_series_forecast.svg" alt="Time-series example with input values x_t, forecasts p_t, and targets y_t equal to x at t plus delta t, with mean squared error loss" style="width:84%;height:auto;">
</figure>

---

## Time-series example: inputs, forecasts and targets

- Input: $x_t$ — e.g. `[0.5, 1.0, 1.4, 1.7, 1.9, 1.6, 1.2, 0.7]`.
- Forecast: $p_t$ — model output at each step.
- Target: $y_t = x_{t+\Delta t}$; in the example $\Delta t = 2$.
- Loss over $T$ steps:

$$J = \frac{1}{T}\sum_{t=1}^{T}(p_t - y_t)^2$$

<div class="callout">
The target only exists near the end of the observed window; errors are evaluated where $x_{t+\Delta t}$ is available.
</div>

---

## Forward pass and loss

- Run the forward pass and cache hidden states.
- Compute a prediction and loss wherever a target exists.
- Sum or average per-step losses into the total loss.

<figure>
<img src="assets/06/forward_loss.svg" alt="Three unrolled recurrent cells with predictions and per-step losses whose sum is the total loss" style="width:78%;height:auto;">
</figure>

---

## Backpropagation through time (BPTT)

- Backpropagate from the total loss through the unrolled graph.
- Gradients flow backward from each step to earlier hidden states.
- Accumulate gradients in the shared weights $\mathbf{W}_{hh}$ and $\mathbf{W}_{xh}$.

<figure>
<img src="assets/06/bptt.svg" alt="Unrolled recurrent network with forward arrows in grey and backward gradient arrows in red, accumulating at the shared weights" style="width:80%;height:auto;">
</figure>

---

## Why gradients vanish or explode

- BPTT multiplies repeated factors of $\mathbf{W}_{hh}$ and the activation Jacobian.<sup class="cite"><a href="https://doi.org/10.1109/72.279181">6</a></sup>
- Largest singular value **> 1** → gradients **explode**.
- Largest singular value **< 1** → gradients **vanish**.

<figure>
<img src="assets/06/gradient_problems.svg" alt="Vanishing gradient shrinks at each backward step; exploding gradient grows at each backward step" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://doi.org/10.1109/72.279181">[6]</a> Bengio, Simard &amp; Frasconi (1994). Learning Long-Term Dependencies with Gradient Descent is Difficult.</div>

---

## Vanishing gradient: a simple experiment

- A network is trained to keep **one bit** of information for $T$ steps.
- The probability of success $P(\text{success}\mid T)$ decreases **exponentially** as $T$ increases.

<figure>
<img src="assets/06/vanishing_memory.svg" alt="Bar chart showing probability of remembering one bit decaying from near one to below 0.1 as memory length T grows" style="width:78%;height:auto;">
</figure>

<div class="refs"><a href="https://doi.org/10.1109/72.279181">[6]</a> Bengio, Simard &amp; Frasconi (1994). Learning Long-Term Dependencies with Gradient Descent is Difficult.</div>

---

## Sigmoid and tanh derivatives

- Sigmoid derivative reaches at most **0.25**; away from zero it is much smaller.
- Tanh derivative is at most **1** and is strictly below 1 when $\tanh(x)\neq 0$.
- Multiplying many such derivatives shrinks the gradient.

<figure>
<img src="assets/06/activation_derivatives.svg" alt="Plots of sigmoid and tanh together with their derivatives; sigmoid derivative is at most 0.25 and tanh derivative at most 1" style="width:90%;height:auto;">
</figure>

---

## Chain rule through time

For a loss $J_{t+1}$ that depends on hidden state $\mathbf{h}_{t-1}$:

$$\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \operatorname{diag}\!\big(\tanh'(\cdot)\big)\,\mathbf{W}_{hh}$$

$$\frac{\partial J_{t+1}}{\partial \mathbf{h}_{t-1}} = \frac{\partial J_{t+1}}{\partial \mathbf{h}_{t+1}} \cdot \frac{\partial \mathbf{h}_{t+1}}{\partial \mathbf{h}_t} \cdot \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}$$

- Each factor contains $\mathbf{W}_{hh}$ and an activation derivative; the product over many steps grows or decays exponentially.
- Ideally we want $\partial \mathbf{h}_\tau / \partial \mathbf{h}_{\tau-1} \approx 1$ so information can travel across many steps.

<div class="refs"><a href="https://doi.org/10.1109/72.279181">[6]</a> Bengio, Simard &amp; Frasconi (1994). Learning Long-Term Dependencies with Gradient Descent is Difficult.</div>

---

## Gradient clipping and remedies

- **Gradient clipping:** rescale gradients whose norm exceeds a threshold; limits exploding gradients, but does **not** fix vanishing.
- Desired local derivative $\partial \mathbf{h}_\tau / \partial \mathbf{h}_{\tau-1} \approx 1$.
- More advanced architectures attack the problem directly: **gated cells**, **skip connections** and **truncated** training.

<div class="callout warn">
Clipping keeps training stable when gradients spike; it cannot recreate information that has already vanished.
</div>

<div class="refs"><a href="https://doi.org/10.1109/72.279181">[6]</a> Bengio, Simard &amp; Frasconi (1994). Learning Long-Term Dependencies with Gradient Descent is Difficult.</div>

---

## Truncated BPTT (TBTT)

- Real streams such as all of Wikipedia are too long for full BPTT: forward and backward passes would be effectively infinite.
- Split the sequence into fixed-length segments.
- Carry the hidden state **forward** across segment boundaries (detach it from the graph).
- Backpropagate only inside each segment.

<figure>
<img src="assets/06/truncated_bptt.svg" alt="A sequence divided into three segments with hidden state carried forward across boundaries and backward gradients truncated inside each segment" style="width:94%;height:auto;">
</figure>

---

## Architectural remedies

- **Skip connections** across time: $\mathbf{h}_t = g(\mathbf{x}_t, \mathbf{h}_{t-1}, \mathbf{h}_{t-s})$.
- **Stacked RNNs**: $\mathbf{h}_t^{(l)} = g(\mathbf{h}_t^{(l-1)}, \mathbf{h}_{t-1}^{(l)})$.
- **Bidirectional RNNs** read past and future context; deep bidirectional stacks combine both.

<figure>
<img src="assets/06/rnn_variants.svg" alt="Schematic panels of a skip connection across time, a stacked RNN and a bidirectional RNN" style="width:86%;height:auto;">
</figure>

---

## Why gates?

Long dependencies fade or explode, yet some tasks need both short- and long-term memory.

> "I am from Hamburg. I moved to Norway 14 years ago. My native language is German."

To predict the last word, a model needs learned control to **keep**, **forget**, **write** and **expose** information.<sup class="cite"><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">2</a></sup>

<div class="refs"><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">[2]</a> Olah (2015). Understanding LSTM Networks.</div>

---

## Long short-term memory (LSTM)

LSTM<sup class="cite"><a href="https://doi.org/10.1162/neco.1997.9.8.1735">3</a></sup> separates memory from output:

- **Cell state** $\mathbf{c}_t$: long-term memory.
- **Hidden state** $\mathbf{h}_t$: current output.
- Three sigmoid gates: **forget**, **input** and **output**.
- Additive cell-state updates ease gradient flow.

<figure>
<img src="assets/06/lstm_cell.svg" alt="LSTM cell with cell state running along the top, forget gate multiplying old memory, input gate and candidate adding new content, and output gate exposing the hidden state" style="width:66%;height:auto;">
</figure>

<div class="refs"><a href="https://doi.org/10.1162/neco.1997.9.8.1735">[3]</a> Hochreiter &amp; Schmidhuber (1997). Long Short-Term Memory.<br><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">[2]</a> Olah (2015). Understanding LSTM Networks.</div>

---

## Inside LSTM gates

- **Forget gate** $f_t$: scales the old cell state (0 = erase, 1 = keep).
- **Input gate** $i_t$ and candidate $\tilde{c}_t$: decide what new content to write.
- **Output gate** $o_t$: decides how much of the cell state to expose.
- All gates are continuous sigmoids; they are rarely exactly 0 or 1.

<figure>
<img src="assets/06/lstm_gates.svg" alt="Three panels showing LSTM forget gate, input gate plus candidate, and output gate equations and behaviour" style="width:90%;height:auto;">
</figure>

<div class="refs"><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">[2]</a> Olah (2015). Understanding LSTM Networks.</div>

---

## LSTM equations, parameters and costs

$$\begin{aligned}
\mathbf{f}_t &= \sigma(\mathbf{W}_f[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_f) & \text{forget gate}\\
\mathbf{i}_t &= \sigma(\mathbf{W}_i[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_i) & \text{input gate}\\
\mathbf{o}_t &= \sigma(\mathbf{W}_o[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_o) & \text{output gate}\\
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_c[\mathbf{h}_{t-1},\mathbf{x}_t] + \mathbf{b}_c) & \text{candidate}\\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t & \text{new cell state}\\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t) & \text{cell output}
\end{aligned}$$

- Parameters: $\mathbf{W}_i, \mathbf{W}_c, \mathbf{W}_o, \mathbf{W}_f$ and $\mathbf{b}_i, \mathbf{b}_c, \mathbf{b}_o, \mathbf{b}_f$.
- Parameter count: $4\,(N_i N_o + N_o^2 + N_o)$. With 100 input features and 256 units: **365,568** parameters (biases included).
- Downside: more memory and compute, long training time, and gates are never exactly 0 or 1.

<div class="refs"><a href="https://doi.org/10.1162/neco.1997.9.8.1735">[3]</a> Hochreiter &amp; Schmidhuber (1997). Long Short-Term Memory.<br><a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">[2]</a> Olah (2015). Understanding LSTM Networks.</div>

---

## Gated recurrent units (GRU)

GRU<sup class="cite"><a href="https://arxiv.org/abs/1406.1078">4</a></sup> merges the forget and input gates:

- **Reset gate** $r_t$: how much previous state to expose to the candidate.
- **Update gate** $z_t$: blend old state and candidate.
- No separate cell state; fewer parameters than LSTM.
- Performance versus LSTM is task-dependent.

<figure>
<img src="assets/06/gru_cell.svg" alt="GRU cell diagram with reset gate, candidate, update gate and blend producing h_t, with equations along the bottom" style="width:64%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1406.1078">[4]</a> Cho et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.</div>

---

## LSTM vs GRU

| | LSTM | GRU |
|---|---|---|
| Memory | cell state $\mathbf{c}_t$ + hidden $\mathbf{h}_t$ | hidden state $\mathbf{h}_t$ only |
| Gates | forget, input, output | reset, update |
| Parameters | 4 gates: $4(N_iN_o + N_o^2 + N_o)$ | 3 gates: $3(N_iN_o + N_o^2 + N_o)$ |
| Strengths | explicit long-term memory control | simpler and cheaper |

<div class="callout">
With 100 input features and 256 units, GRU has 274,176 parameters versus 365,568 for LSTM. Neither variant dominates on every task.
</div>

---

## xLSTM: extended long short-term memory

- Key limitations of LSTMs:
  - inability to **revise storage decisions**,
  - limited **storage capacity**,
  - lack of **parallelisability**.
- xLSTM<sup class="cite"><a href="https://arxiv.org/abs/2405.04517">5</a></sup>:
  - introduces **exponential gating**,
  - adds new memory structures,
  - removes memory mixing, allowing parallel computation.

<div class="callout good">
Gating is still an active design space: xLSTM revisits the LSTM recipe for modern parallel hardware.
</div>

<div class="refs"><a href="https://arxiv.org/abs/2405.04517">[5]</a> Beck et al. (2024). xLSTM: Extended Long Short-Term Memory.</div>

---

## Summary and next lecture

**Key takeaways**

- RNNs share weights across time and keep a hidden state; they handle variable-length sequences with few parameters.
- BPTT gradients vanish or explode because of repeated matrix and activation-derivative factors.
- Clipping stabilises exploding gradients; truncation and architectural changes help with long dependencies.
- Gates control memory: **LSTM** (cell state plus three gates), **GRU** (reset and update gates) and **xLSTM**.

**Next:** Lecture 7 — Attention and Transformers.

<div class="refs">Reading: <a href="https://d2l.ai/chapter_recurrent-neural-networks/index.html">Dive into Deep Learning — Recurrent Neural Networks</a>; <a href="https://d2l.ai/chapter_recurrent-modern/index.html">Modern Recurrent Neural Networks</a>.</div>
