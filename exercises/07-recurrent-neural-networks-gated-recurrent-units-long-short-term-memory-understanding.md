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

# Understanding exercises

**Attention and Transformers**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 7*

---

## Problem 1 — The sequence-to-sequence bottleneck

**Given:** an encoder–decoder recurrent network for neural machine translation. The encoder reads the source sequence and compresses it into a final fixed-size hidden state; the decoder generates the target sequence from that state.

**Task:**

1. Describe the encoder–decoder setup and the role of the final encoder state.
2. Explain why this fixed-size bottleneck is a problem, especially for long sentences.
3. Explain how attention changes the decoder's access to the source sequence.

---

## Problem 2 — Attention for neural machine translation

Encoder annotations are $\mathbf{h}_j$ for source positions $j=1,\dots,T_x$. With previous decoder state $\mathbf{s}_{i-1}$:

$$e_{ij}=a(\mathbf{s}_{i-1},\mathbf{h}_j),\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_k \exp(e_{ik})},\qquad
\mathbf{c}_i=\sum_j \alpha_{ij}\mathbf{h}_j.$$

**Task:**

1. Explain how the decoder looks back at all encoder states.
2. Explain how the attention weights are computed and used to form the weighted context vector.
3. Explain how the attention weights give soft alignments between source and target positions, learned without word-alignment supervision.

---

## Problem 3 — Why a Transformer for news classification?

**Given:** a dataset of 120,000 labeled short news texts in four classes (world, sports, business, technology) and 7,600 unlabeled short news texts.

**Task:** You decide that a Transformer model like BERT could be a good starting point. Briefly explain why.

- Do not use pretrained weights or fine-tuning in this problem.
- Prebuilt models from libraries such as HuggingFace are allowed.
