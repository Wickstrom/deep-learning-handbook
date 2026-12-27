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

An encoder–decoder sequence model:

- The **encoder** compresses the source into one final hidden state.
- The **decoder** generates the target from that state, one token at a time.

**Bottleneck:** the whole source must fit in one fixed-size vector; long sentences suffer.

<figure>
<img src="assets/07/seq2seq_bottleneck.svg" alt="Encoder RNN reads the source tokens and compresses them into a single bottleneck state; decoder RNN generates the target tokens from it" style="width:92%;height:auto;">
</figure>

---

## Attention in neural machine translation

Attention<sup class="cite"><a href="https://arxiv.org/abs/1409.0473">1</a></sup> removes the single-vector bottleneck:

- The encoder keeps a state for every source position.
- At each decoder step, the decoder scores all encoder states and forms a weighted context vector.
- Attention weights give soft alignments, learned without word-alignment supervision.

<figure>
<img src="assets/07/attention_alignment.svg" alt="Encoder states for the source tokens with attention weights 0.05, 0.15 and 0.80 feeding a context vector into the decoder" style="width:64%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1409.0473">[1]</a> Bahdanau, Cho &amp; Bengio (2015). Neural Machine Translation by Jointly Learning to Align and Translate.</div>

---

## Attention: storing and retrieving information

Attention is a general lookup mechanism:

- **Keys** and **values** store feature vectors.
- A **query** scores the keys; softmax gives attention weights.
- The output is a weighted average of the values.

<figure>
<img src="assets/07/qkv_retrieval.svg" alt="Query key and value retrieval: a query scores three keys, softmax gives three attention weights, and the weighted values combine into the output" style="width:46%;height:auto;">
</figure>

---

## Soft vs hard attention

- **Soft attention** uses the softmax weights; differentiable and trained end-to-end.
- **Hard attention** samples locations; cheaper but stochastic and non-differentiable.
- Hard attention needs reinforcement or a continuous relaxation.

<figure>
<img src="assets/07/soft_hard_attention.svg" alt="Soft attention mixes all five locations with softmax weights and is differentiable; hard attention samples one location and is stochastic" style="width:72%;height:auto;">
</figure>

---

## Attention for image captioning

*Show, Attend and Tell*<sup class="cite"><a href="https://arxiv.org/abs/1502.03044">2</a></sup>:

- A CNN encodes the image into a grid of feature vectors.
- The previous hidden state queries the image locations.
- A weighted sum gives a context vector for the next word.

<figure>
<img src="assets/07/captioning_attention.svg" alt="A three by three image feature grid with attention weights, feeding a context vector into a decoder RNN that predicts the word cat" style="width:78%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1502.03044">[2]</a> Xu et al. (2015). Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.</div>

---

## Attention scoring

- **Additive**<sup class="cite"><a href="https://arxiv.org/abs/1409.0473">1</a></sup>: learned compatibility function.
- **Multiplicative** (dot-product): inner product; scaling stabilises it.<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">3</a></sup>
- **Masking** sets forbidden keys to $-\infty$ before softmax.
- Attention weights form an alignment matrix; each row sums to 1.

<figure>
<img src="assets/07/alignment_matrix.svg" alt="Attention weight matrix between the source tokens the cat sat on the mat and the target tokens katten satt på matten" style="width:68%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1409.0473">[1]</a> Bahdanau, Cho &amp; Bengio (2015). Neural Machine Translation by Jointly Learning to Align and Translate.<br><a href="https://arxiv.org/abs/1706.03762">[3]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## From recurrent attention to Transformers

The Transformer<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">3</a></sup> replaces recurrence with attention:

- Builds the sequence model from **self-attention**.
- Processes all positions in parallel during training.
- Applies to text, images, audio and video.

<figure>
<img src="assets/07/recurrence_vs_self_attention.svg" alt="Recurrence processes hidden states one step at a time; self-attention connects all tokens to a shared attention layer in parallel" style="width:74%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[3]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## Summary and next lecture

**Key takeaways**

- Sequence-to-sequence models compress the source into a bottleneck.
- Attention builds a context vector from encoder states; alignment is learned.
- The query–key–value view applies across modalities.
- The Transformer replaces recurrence with self-attention.

**Next:** Lecture 8 — Transformers and Beyond: how Transformers work.

<div class="refs">Reading: <a href="https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html">Dive into Deep Learning — Attention Mechanisms and Transformers</a>.</div>
