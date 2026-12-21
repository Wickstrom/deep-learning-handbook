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

# Recurrent Neural Networks, Gated Recurrent Units and Long Short-Term Memory

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 7 · 10 February*

Kristoffer Wickstrøm

---

## Lecture outline

- From vanishing gradients to gating
- Long short-term memory (LSTM)
- Gated recurrent units (GRU)
- Attention and soft vs hard attention
- Sequence-to-sequence models and neural machine translation

---

## Why gates?

A plain recurrent network has to update its hidden state at every step. When a dependency spans many time steps, the gradient signal either vanishes or explodes.

Consider the sentence:

> “I am from Hamburg. I moved to Norway 14 years ago. My native language is German.”

To predict the final word, the model must remember information from the beginning while processing and updating many intervening words. A useful memory system needs to:

- **keep** old information when it is still relevant;
- **forget** information that is no longer needed;
- **add** new information at the right moment;
- **expose** only the part of memory needed for the current output.

Gates provide learned, data-dependent control over these operations.

---

## Long short-term memory (LSTM)

The LSTM (Hochreiter & Schmidhuber, 1997) separates memory from output:

- The **cell state** is a dedicated memory path that runs through time.
- The **hidden state** is the cell's output at the current step, exposed to the next layer or prediction head.
- Three gates, each computed with a sigmoid, control information flow:
  - the **forget gate** decides how much of the old cell state to keep;
  - the **input/update gate** decides how much of a new candidate to add;
  - the **output gate** decides how much of the cell state to expose.
- A tanh candidate proposes new content for the cell state.

The cell-state update is additive, which creates a more direct path for gradients through time than repeated multiplication alone.

---

## Inside the LSTM gates

| Gate | Role | Learned behaviour |
|---|---|---|
| Forget | Controls old cell content | Close to 0: erase old content; close to 1: keep it |
| Input / update | Controls new candidate | Close to 0: no update; close to 1: write candidate |
| Output | Controls exposed state | Close to 0: hide state; close to 1: expose cell state |

- Gate values are continuous sigmoids, not binary switches. They are rarely exactly 0 or 1.
- The candidate is produced by a tanh layer from the current input and previous hidden state.
- The forget gate lets the network reset memory; the input gate lets it store new information; the output gate decouples what is stored from what is currently useful.

---

## LSTM costs and extensions

LSTM advantages come at a price:

- More parameters than a plain RNN because there are separate weight sets for each gate and the candidate.
- More memory and computation per time step, especially with many units and long sequences.
- Training can still be slow, and gates do not guarantee perfect long-term memory.
- The original LSTM has no explicit mechanism to revise storage decisions and mixes memory components in ways that limit parallel computation.

**xLSTM** (Beck et al., 2024) addresses these limitations with exponential gating, new memory structures and a parallelizable formulation that removes memory mixing.

---

## Gated recurrent units (GRU)

The GRU (Cho et al., 2014) is a simpler gated recurrent architecture:

- **Reset gate:** controls how much of the previous hidden state enters the candidate computation.
- **Update gate:** combines the roles of the LSTM's forget and input gates, interpolating between keeping the old state and adopting a new candidate.
- The hidden state is updated directly; there is no separate cell state.
- Fewer gates mean fewer parameters and less computation than an LSTM.

For the same input and hidden size, a GRU typically uses about three quarters of the LSTM's gate-related parameters. LSTM and GRU performance is task- and data-dependent; neither is universally better. Newer gated architectures continue to explore this design space.

---

## Attention: storing and retrieving information

Attention is a general mechanism for retrieving relevant information from a set of stored features.

- A model stores a collection of feature vectors, or keys and values.
- A query, usually derived from the current hidden state, is compared with the stored features.
- The similarities are turned into attention weights with a softmax.
- The output is a weighted average of the stored values, so the model focuses on the most relevant parts.

**Soft attention** uses the softmax weights directly and is differentiable.

**Hard attention** samples one or a few features according to the weights. It is cheaper to inspect but stochastic and non-differentiable; training needs reinforcement or a relaxation.

---

## Attention for image captioning

Attention was applied to caption generation in *Show, Attend and Tell* (Xu et al., 2015):

- A CNN encodes an image into a grid of feature maps: each spatial location has a feature vector.
- The RNN decoder maintains a hidden state and generates one word at a time.
- At each step, the previous decoder state acts as a query that scores every image location.
- The attention weights are normalised, and a weighted sum of image features becomes the context vector for the next word.
- The decoder can therefore focus on the region relevant for the current word — for example, a person, an animal or an object.

Visualizing the attention weights shows which image regions the model uses at each step.

---

## Sequence-to-sequence models and the bottleneck

A sequence-to-sequence model uses an encoder–decoder architecture:

- The **encoder** reads the source sequence and compresses it into a final hidden state.
- The **decoder** starts from that state and generates the target sequence one token at a time.
- This works across sequence lengths and modalities and became the basis for neural machine translation.

**The bottleneck problem:** the encoder must fit the entire source meaning into one fixed-size vector. This limits capacity, leaves the encoder with weak gradients and lets the decoder mostly ignore early encoder states. Long sentences suffer most.

---

## Attention in neural machine translation

Attention removes the single-vector bottleneck:

- The encoder keeps a state for every source position instead of only the final state.
- At each decoder step, the decoder scores all encoder states and computes attention weights.
- A weighted combination of encoder states becomes the context vector for that decoder step.
- The decoder can look back at the source whenever it needs to, and the attention weights reveal soft alignments between source and target words.
- Alignment is learned from translation data without explicit word-alignment supervision.

This encoder–decoder-plus-attention design directly motivated the Transformer architecture in Lecture 8.

---

## Summary and next lecture

**Key takeaways**

- Gating lets recurrent networks learn what to keep, forget, write and expose.
- LSTM separates cell state and hidden state with forget, input and output gates; GRU merges the gates and removes the separate cell state.
- Attention retrieves relevant features by computing softmax weights over stored representations; soft attention is differentiable, hard attention is stochastic.
- Sequence-to-sequence models compress the source into a bottleneck; attention lets the decoder look back at every encoder state and learn soft alignments.
- These ideas are the bridge from RNNs to Transformers and modern machine translation.

**Next:** Lecture 8 — Attention and application vision: Transformers.

**Reading:** *Dive into Deep Learning* — [Modern Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-modern/index.html) and [Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html).
