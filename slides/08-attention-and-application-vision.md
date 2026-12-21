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

# Attention and Application Vision

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 8 · 12 February*

Kristoffer Wickstrøm

---

## Lecture outline

- The Transformer architecture
- Self-attention and multi-head attention
- Pretraining, instruction tuning and in-context learning
- Vision Transformers, Swin and ConvNeXt
- Multi-modal transformers

---

## From recurrent attention to Transformers

Recurrent encoder–decoder models process sequences step by step, and attention lets the decoder look back at encoder states. The Transformer (Vaswani et al., 2017) takes the next step:

- Removes recurrence entirely and builds the sequence model from **self-attention**.
- Processes all positions in parallel during training, making much better use of modern hardware.
- Makes fewer assumptions about the data than CNNs or RNNs; the same architecture applies to text, images, audio and video.
- Vertex sequence models with attention for machine translation became the foundation of modern language and vision-language models.

---

## Self-attention and multi-head attention

In self-attention, every position attends to every other position in the sequence:

- Each token is projected into a **query**, a **key** and a **value** representation.
- The query at one position is compared with the keys at all positions.
- The resulting attention scores are normalised with a softmax and used to weight the values.
- The output at each position is a weighted summary of information from the whole sequence.

**Multi-head attention** runs several attention operations in parallel with different projections. Each head can specialize in a different relation, such as local context, long-range dependencies or syntactic structure. The heads are concatenated and projected back to the model dimension.

---

## The Transformer architecture

The original Transformer is an encoder–decoder model:

- **Encoder stack:** each block has self-attention, a position-wise feed-forward network, residual connections and layer normalization.
- **Decoder stack:** adds masked self-attention, so a position cannot look at future target tokens, plus cross-attention over the encoder states.
- **Positional encoding:** since self-attention has no inherent order, positional information is injected into the token representations.
- **Output head:** projects the final decoder states to a distribution over the vocabulary.

Training is parallel across sequence positions, but autoregressive generation at inference is still sequential.

---

## Pretraining and prompting

Transformers are usually pretrained on large unlabelled corpora before being adapted:

- **Masked language modelling:** hide some tokens and train the model to predict them from context.
- **Next-token prediction:** train on the next token in a sequence, the standard objective for generative language models.
- **Next-sentence prediction** and other auxiliary objectives were used in early pretraining.
- **Instruction tuning:** fine-tune a pretrained model on examples of instructions paired with desired responses.
- **In-context learning:** put a few examples and a task description in the prompt and let the model infer the task without weight updates.

Interpretations of in-context learning include ordinary few-shot learning and the view that the model implicitly evaluates the loss over different token positions as context grows.

---

## Vision Transformer (ViT)

A standard Transformer expects a sequence of tokens, so an image must be converted into tokens:

- Split the image into fixed-size patches, for example 16 by 16 pixels.
- Flatten each patch and project it linearly to a patch embedding.
- Add positional embeddings and a special classification token.
- Feed the token sequence through a Transformer encoder.
- Use the classification token's final representation for the image-level prediction.

Because self-attention is global from the first layer, ViT can model long-range relationships directly. However, it has weaker built-in vision priors than a CNN and is data-hungry: it outperforms strong CNNs when pretrained on very large datasets, but on small data CNNs often win.

---

## Inductive bias, Swin and ConvNeXt

- **CNN inductive biases:** local receptive fields, weight sharing, pooling and stride bring translation equivariance and allow convergence with less data.
- **ViT inductive biases:** global attention and fewer assumptions; strong scaling properties but weak performance in low-data regimes.
- **Transfer learning benefit** increases when the dataset is small and when the model has less inductive bias. Feature reuse differs across domains, which matters in medical imaging.
- **Swin Transformer:** computes attention within local shifted windows, then merges patches hierarchically to build multi-scale features.
- **ConvNeXt:** starts from a ResNet-50 and modernizes its design toward Swin, showing that modernized CNNs remain competitive on classification, segmentation and detection.

**Emergent properties:** self-supervised ViT features can show semantic segmentation and object-focused attention without being trained for those tasks.

---

## Multi-modal transformers

Multi-modal models combine vision and language — and sometimes audio or video — in one architecture:

- **Modality-specific encoders:** a vision encoder processes images and a text encoder processes language.
- **Fusion:** a linear projection, cross-attention layer or more complex module aligns and combines the representations.
- **Flamingo:** connects a vision encoder to a language model with cross-attention and gated fusion, enabling few-shot visual-language tasks.
- **Perceiver:** uses a small latent array and iterative cross-attention to handle many modalities and inputs without modality-specific assumptions.
- **Large vision-language models:** a vision encoder, a linear projection and a large language model can follow visual instructions and answer questions about images.

The trade-off is between modality-specific design — strong priors, efficient encoders — and joint models that share computation and generalise across modalities.

---

## Summary and next lecture

**Key takeaways**

- Transformers replace recurrence with self-attention, enabling parallel sequence processing and strong scaling.
- Multi-head attention, positional encoding, residual connections and layer normalization make deep Transformers trainable.
- Pretraining, instruction tuning and prompting let one model adapt to many tasks.
- ViTs turn images into patch tokens; Swin adds local attention and hierarchy; ConvNeXt modernizes CNNs along similar lines.
- Multi-modal Transformers connect vision and language through encoders and fusion, leading to large visual-language assistants.

**Next:** Lecture 9 — Autoencoders.

**Reading:** *Dive into Deep Learning* — [Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html); papers by Vaswani et al. (2017), Dosovitskiy et al. (2020), Liu et al. (2021, 2022) and Alayrac et al. (2022).
