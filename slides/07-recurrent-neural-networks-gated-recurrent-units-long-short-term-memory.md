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

# Attention and Transformers

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 7 · 10 February*

Kristoffer Wickstrøm

---

## Lecture outline

- Sequence-to-sequence models and the bottleneck
- Attention in neural machine translation
- Storing and retrieving information
- Soft vs hard attention
- Attention for image captioning
- Attention scoring
- From recurrent attention to Transformers

---

## Sequence-to-sequence models and the bottleneck

A sequence-to-sequence model uses an encoder–decoder architecture:

- The **encoder** reads the source sequence and compresses it into a final hidden state.
- The **decoder** starts from that state and generates the target one token at a time.

**The bottleneck problem:** the encoder must fit the entire source meaning into one fixed-size vector. This limits capacity, weakens encoder gradients, and hurts long sentences most.

<figure>
<img src="assets/07/seq2seq_bottleneck.svg" alt="Encoder RNN reads the source tokens and compresses them into a single bottleneck state; decoder RNN generates the target tokens from it" style="width:92%;height:auto;">
</figure>

---

## Attention in neural machine translation

Attention removes the single-vector bottleneck:

- The encoder keeps a state for every source position.
- At each decoder step, the decoder scores all encoder states and forms a weighted context vector.
- The decoder can look back at the source whenever needed.
- Attention weights reveal soft alignments between source and target words, learned without word-alignment supervision.

<figure>
<img src="assets/07/attention_alignment.svg" alt="Encoder states for the source tokens with attention weights 0.05, 0.15 and 0.80 feeding a context vector into the decoder" style="width:64%;height:auto;">
</figure>

---

## Attention: storing and retrieving information

Attention is a general mechanism for retrieving relevant information:

- A model stores feature vectors, or **keys** and **values**.
- A **query** is compared with the keys; similarities become attention weights through a softmax.
- The output is a weighted average of the values, focusing on the most relevant parts.

> **Placeholder — figure:** a query scores keys and returns a weighted sum of values.

---

## Soft vs hard attention

- **Soft attention** uses the softmax weights directly; it is differentiable and trained end-to-end.
- **Hard attention** samples one or a few locations. It is cheaper to compute but stochastic and non-differentiable.
- Hard attention needs reinforcement or a continuous relaxation for training.

---

## Attention for image captioning

*Show, Attend and Tell* (Xu et al., 2015) applied attention to caption generation:

- A CNN encodes an image into a grid of feature vectors.
- At each decoder step, the previous hidden state acts as a query over image locations.
- A weighted sum of image features gives a context vector for the next word, focusing on the relevant region.

Visualizing attention weights shows where the model looks for each word.

> **Placeholder — figure:** image captioning with attention over image regions.

---

## Attention scoring

Attention scores compare a query with each key:

- **Additive** (Bahdanau) scoring uses a learned compatibility function.
- **Multiplicative** (dot-product) scoring uses the inner product; scaling stabilises it.
- **Masking** sets forbidden keys to $-\infty$ before softmax.

> **Placeholder — figure:** attention weights as a soft alignment matrix.

---

## From recurrent attention to Transformers

Recurrent encoder–decoder models process tokens step by step, and attention lets the decoder look back at encoder states. The Transformer (Vaswani et al., 2017) takes the next step:

- Removes recurrence and builds the sequence model from **self-attention**.
- Processes all positions in parallel during training, using modern hardware well.
- Makes fewer assumptions about the data; the same architecture applies to text, images, audio and video.
- Encoder–decoder sequence models with attention for machine translation became the foundation of modern language and vision-language models.

---

## Summary and next lecture

**Key takeaways**

- Sequence-to-sequence models compress the source into a bottleneck.
- Attention lets the decoder score every encoder state and build a context vector; alignment is learned.
- The same query–key–value view applies to image captioning and other modalities.
- Soft attention is differentiable; hard attention is stochastic.
- The Transformer removes recurrence and relies on attention.

**Next:** Lecture 8 — Transformers and Beyond: how Transformers work.

**Reading:** *Dive into Deep Learning* — [Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html); Bahdanau et al. (2015); Xu et al. (2015); Vaswani et al. (2017).
