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

# Transformers and Beyond

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 8 · 12 February*

Kristoffer Wickstrøm

---

## Lecture outline

- Self-attention and multi-head attention
- Transformer block, positional encoding and residuals
- Encoder-only, decoder-only and encoder–decoder models
- Training and pretraining (brief)
- Vision Transformer (ViT) and self-supervised ViT
- Swin, ConvNeXt and multi-modal transformers

---

## Self-attention: query, key and value

As in Lecture 7, attention compares queries with keys and returns weighted values. In self-attention, every position attends to every position in the sequence:

- Each token is projected into a **query** $\mathbf{q}$, a **key** $\mathbf{k}$ and a **value** $\mathbf{v}$.
- The query at one position is compared with the keys at all positions.
- Softmax weights over the keys combine the values into a weighted summary for that position.

> **Placeholder — figure:** tokens projected to queries, keys and values; one query attends to all keys and returns weighted values.

---

## Scaled dot-product attention

Attention compares queries and keys with a dot product:

$$\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\right)\mathbf{V}$$

- Scaling by $\sqrt{d_k}$ keeps the logits stable as the head dimension grows.
- Softmax normalises each query's scores into weights over all keys.
- **Masking** sets forbidden scores to $-\infty$ before softmax, for example padding or future tokens.

---

## Multi-head attention

- Several attention heads run in parallel with different learned projections.
- Each head can specialise in a different relation, such as local context, long-range dependencies or syntax.
- Head outputs are concatenated and projected back to the model dimension:

$$\mathrm{MultiHead}(\mathbf{X}) = [\mathrm{head}_1, \dots, \mathrm{head}_m]\mathbf{W}_O$$

> **Placeholder — figure:** input split into multiple heads, attended in parallel, concatenated and projected.

---

## Positional encoding

Self-attention is permutation-invariant: it has no built-in sense of order.

- Positional encodings are added to token embeddings before the first block.
- Sinusoidal encodings use fixed frequencies; learned embeddings are another option.
- They let the model distinguish positions and relative distances.

> **Placeholder — figure:** token embeddings plus positional encoding; example sinusoidal patterns.

---

## The Transformer encoder block

Each encoder layer combines:

- **Multi-head self-attention** over all tokens in the sequence.
- A **position-wise feed-forward network** applied to each token independently.
- **Residual connections and layer normalization** around each sublayer:

$$\mathbf{z} = \mathrm{LN}(\mathbf{x} + \mathrm{Attention}(\mathbf{x})), \quad \mathbf{y} = \mathrm{LN}(\mathbf{z} + \mathrm{FFN}(\mathbf{z}))$$

> **Placeholder — figure:** Transformer encoder block with attention, feed-forward network, residual connections and normalization.

---

## Decoder, causal masking and cross-attention

- Decoder blocks add **masked self-attention**: a position cannot attend to future tokens.
- **Cross-attention** lets each decoder position attend to all encoder states.
- This encoder–decoder design matches sequence-to-sequence tasks such as translation.
- Decoder-only models keep masked self-attention and drop the encoder.

> **Placeholder — figure:** encoder–decoder Transformer with masked self-attention and cross-attention.

---

## Residual connections and layer normalization

- Residual connections add each sublayer's input to its output, easing gradient flow in deep stacks.
- Layer normalization stabilises activations across the feature dimension for each token.
- Pre-norm blocks normalise before the sublayer; post-norm blocks normalise after it.

> **Placeholder — figure:** residual branch and layer-normalization placement (pre-norm vs post-norm).

---

## Encoder-only, decoder-only and encoder–decoder

Three Transformer families serve different tasks:

- **Encoder-only** (for example BERT): bidirectional attention; good for classification, embeddings and retrieval.
- **Decoder-only** (for example GPT): causal attention; good for generation and in-context learning.
- **Encoder–decoder** (the original Transformer, T5): the encoder reads the source and the decoder generates the target.

> **Placeholder — figure or table:** compare the three families and their attention masks.

---

## Training and pretraining (brief)

- **Masked language modelling** predicts hidden tokens from context (encoder-style).
- **Next-token prediction** predicts the next token (decoder-style).
- Large-scale pretraining, instruction tuning and in-context learning turn Transformers into general assistants.

> **Placeholder — content:** expand later.

---

## Vision Transformer (ViT)

A standard Transformer expects a token sequence, so an image must be converted into tokens:

- Split the image into fixed-size patches, for example $16 \times 16$ pixels.
- Flatten each patch and project it linearly to a patch embedding.
- Add positional embeddings and a special classification token.
- Feed the token sequence through a Transformer encoder; use the classification token's final representation for the image-level prediction.

> **Placeholder — figure:** image → patches → linear projection with positions and classification token → Transformer encoder → class.

---

## ViT: inductive bias and data regimes

- Self-attention is global from the first layer, so ViT models long-range relationships directly.
- ViT has weaker built-in vision priors than a CNN and is data-hungry.
- On very large pretraining datasets ViT outperforms strong CNNs; on small datasets CNNs often win.

> **Placeholder — content:** compare training recipes, augmentation and data scale.

---

## Swin and ConvNeXt

- **Swin Transformer:** attention within local shifted windows, then hierarchical patch merging to build multi-scale features.
- **ConvNeXt:** modernises ResNet-50 toward the Swin design and shows that modernised CNNs remain competitive.
- CNN priors (locality, weight sharing, pooling, stride) help in low-data regimes; global attention scales better with data.
- Transfer-learning benefit grows when data are small and the model has less inductive bias.

> **Placeholder — figure:** Swin shifted-window hierarchy and the ConvNeXt block.

---

## Self-supervised ViT and emergent properties

- Self-supervised ViT features can show semantic segmentation and object-focused attention without task-specific training.
- Feature reuse differs across domains, which matters in medical imaging.

> **Placeholder — content:** self-supervised objectives (for example MAE and DINO) and emergent properties.

---

## Multi-modal transformers

- **Modality-specific encoders** process images, text, audio or video.
- **Fusion** aligns modalities with linear projections, cross-attention or gated modules.
- **Examples:** Flamingo connects a vision encoder to a language model with cross-attention; Perceiver uses a latent array and iterative cross-attention; large vision-language models combine a vision encoder, a projection and a language model.
- The trade-off is between modality-specific priors and joint computation that shares capacity across modalities.

> **Placeholder — figure:** modality encoders, fusion module and language model.

---

## Summary and next lecture

**Key takeaways**

- Self-attention compares queries and keys, then combines values; multi-head attention learns several relations in parallel.
- A Transformer block combines attention, feed-forward layers, residual connections and layer normalization; positional encodings supply order.
- Encoder-only, decoder-only and encoder–decoder variants serve different tasks.
- ViT turns images into patch tokens; Swin adds locality and hierarchy; ConvNeXt modernises CNNs.
- Multi-modal Transformers connect vision and language through encoders and fusion.

**Next:** Lecture 9 — Autoencoders.

**Reading:** *Dive into Deep Learning* — [Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html); papers by Vaswani et al. (2017), Dosovitskiy et al. (2020), Liu et al. (2021, 2022) and Alayrac et al. (2022).
