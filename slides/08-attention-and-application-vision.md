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

# Transformers and Beyond

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 8 · 12 February*

Kristoffer Wickstrøm

---

## Lecture outline

- Transformer timeline and architecture
- Self-attention, scaled dot-product and multi-head attention
- Positional encoding, encoder/decoder blocks, residuals and layer norm
- Encoder-only, decoder-only and encoder–decoder families
- Pretraining, instruction tuning and in-context learning
- Vision Transformer (ViT), inductive bias and data regimes
- Swin, ConvNeXt and self-supervised ViT
- Multi-modal transformers
- New material — placeholder

---

## Transformers: a timeline

- Deep learning models make fewer assumptions about the data.
- Hand-crafted features gave way to feature learning; modality-specific models gave way to modality-agnostic models.

<figure>
<img src="assets/08/transformer_timeline.svg" alt="Timeline from AlexNet 2012 to Transformer 2017 to Vision Transformer 2020, with shifts from hand-crafted to learned features and from modality-specific to modality-agnostic models" style="width:90%;height:auto;">
</figure>

- The Transformer was introduced for NLP in 2017<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">1</a></sup> and now applies to text, images, speech, video and more.
- AlexNet<sup class="cite"><a href="https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">18</a></sup> marked the start of large-scale feature learning in vision.

<div class="refs"><a href="https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">[18]</a> Krizhevsky, Sutskever &amp; Hinton (2012). ImageNet Classification with Deep Convolutional Neural Networks.<br><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## The Transformer architecture

- An **encoder** stack maps the source tokens to contextual representations.
- A **decoder** stack generates the target tokens.
- Each stack repeats $N$ identical blocks and uses positional encodings.

<figure>
<img src="assets/08/transformer_architecture.svg" alt="Transformer architecture with encoder and decoder stacks, input and output embeddings plus positional encoding, masked self-attention, cross-attention, feed-forward networks and linear softmax output" style="width:74%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## Self-attention: query, key and value

As in Lecture 7, attention<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">1</a></sup> compares queries with keys and returns weighted values. In self-attention, every position attends to every position in the sequence:

- Each token is projected into a **query** $\mathbf{q}$, a **key** $\mathbf{k}$ and a **value** $\mathbf{v}$.
- The query at one position is compared with the keys at all positions.
- Softmax weights over the keys combine the values into a weighted summary for that position.

<figure>
<img src="assets/08/self_attention_qkv.svg" alt="Each token projects to a query, key and value; the query for cat attends to all keys and combines their values into an output" style="width:74%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## Scaled dot-product attention

$$\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\right)\mathbf{V}$$

- Each query row scores all keys in one matrix multiplication.
- Scaling by $\sqrt{d_k}$ keeps the logits stable as the head dimension grows.
- Softmax normalises each query's scores into weights over all keys.
- **Masking** sets forbidden scores to $-\infty$ before softmax, for example padding or future tokens.

<figure>
<img src="assets/08/scaled_dot_product_attention.svg" alt="Q times K transpose, divided by square root of d_k, optional mask, softmax, and multiplication by V to produce the output" style="width:72%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## Multi-head attention

- Several attention heads<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">1</a></sup> run in parallel with different learned projections.
- Each head can specialise in a different relation, such as local context, long-range dependencies or syntax.
- Head outputs are concatenated and projected back to the model dimension:

$$\mathrm{MultiHead}(\mathbf{X}) = [\mathrm{head}_1, \dots, \mathrm{head}_m]\mathbf{W}_O$$

<figure>
<img src="assets/08/multi_head_attention.svg" alt="Input X is split into three parallel attention heads, concatenated and projected through W_O" style="width:74%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## Positional encoding

Self-attention is permutation-invariant: it has no built-in sense of order.

- Positional encodings<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">1</a></sup> are added to token embeddings before the first block.
- Sinusoidal encodings use fixed frequencies; learned embeddings are another option.
- They let the model distinguish positions and relative distances.

<figure>
<img src="assets/08/positional_encoding.svg" alt="Token embeddings plus positional encodings enter the Transformer encoder; a grid shows sinusoidal patterns at different frequencies and positions" style="width:72%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## The Transformer encoder block

Each encoder layer combines:

- **Multi-head self-attention**<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">1</a></sup> over all tokens in the sequence.
- A **position-wise feed-forward network** applied to each token independently.
- **Residual connections**<sup class="cite"><a href="https://arxiv.org/abs/1512.03385">3</a></sup> and **layer normalization**<sup class="cite"><a href="https://arxiv.org/abs/1607.06450">2</a></sup> around each sublayer:

$$\mathbf{z} = \mathrm{LN}(\mathbf{x} + \mathrm{Attention}(\mathbf{x})), \quad \mathbf{y} = \mathrm{LN}(\mathbf{z} + \mathrm{FFN}(\mathbf{z}))$$

<figure>
<img src="assets/08/transformer_encoder_block.svg" alt="Transformer encoder layer: input x passes through multi-head self-attention, Add and Norm, feed-forward network and Add and Norm, with residual bypass connections around attention and feed-forward" style="width:82%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.<br><a href="https://arxiv.org/abs/1607.06450">[2]</a> Ba, Kiros &amp; Hinton (2016). Layer Normalization.<br><a href="https://arxiv.org/abs/1512.03385">[3]</a> He et al. (2016). Deep Residual Learning for Image Recognition.</div>

---

## Decoder, causal masking and cross-attention

- Decoder blocks add **masked self-attention**<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">1</a></sup>: a position cannot attend to future tokens.
- **Cross-attention** lets each decoder position attend to all encoder states.
- This encoder–decoder design matches sequence-to-sequence tasks such as translation.
- Decoder-only models keep masked self-attention and drop the encoder.

<figure>
<img src="assets/08/encoder_decoder_masking.svg" alt="Encoder uses bidirectional self-attention; decoder uses masked self-attention and cross-attention to encoder states" style="width:62%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.</div>

---

## Residual connections and layer normalization

- Residual connections<sup class="cite"><a href="https://arxiv.org/abs/1512.03385">3</a></sup> add each sublayer's input to its output, easing gradient flow in deep stacks.
- Layer normalization<sup class="cite"><a href="https://arxiv.org/abs/1607.06450">2</a></sup> stabilises activations across the feature dimension for each token.
- Pre-norm blocks normalise before the sublayer; post-norm blocks normalise after it.<sup class="cite"><a href="https://arxiv.org/abs/2002.04745">4</a></sup>

<figure>
<img src="assets/08/pre_post_norm.svg" alt="Pre-norm normalises before each sublayer; post-norm normalises after adding the residual" style="width:76%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1607.06450">[2]</a> Ba, Kiros &amp; Hinton (2016). Layer Normalization.<br><a href="https://arxiv.org/abs/1512.03385">[3]</a> He et al. (2016). Deep Residual Learning for Image Recognition.<br><a href="https://arxiv.org/abs/2002.04745">[4]</a> Xiong et al. (2020). On Layer Normalization in the Transformer Architecture.</div>

---

## Encoder-only, decoder-only and encoder–decoder

Three Transformer families serve different tasks:

- **Encoder-only** (for example BERT<sup class="cite"><a href="https://arxiv.org/abs/1810.04805">5</a></sup>): bidirectional attention; good for classification, embeddings and retrieval.
- **Decoder-only** (for example GPT<sup class="cite"><a href="https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf">6</a></sup>): causal attention; good for generation and in-context learning.
- **Encoder–decoder** (the original Transformer<sup class="cite"><a href="https://arxiv.org/abs/1706.03762">1</a></sup>, T5<sup class="cite"><a href="https://arxiv.org/abs/1910.10683">7</a></sup>): the encoder reads the source and the decoder generates the target.

<figure>
<img src="assets/08/attention_families.svg" alt="Encoder-only BERT uses bidirectional attention; decoder-only GPT uses causal attention; encoder-decoder T5 uses an encoder plus masked decoder" style="width:64%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1706.03762">[1]</a> Vaswani et al. (2017). Attention Is All You Need.<br><a href="https://arxiv.org/abs/1810.04805">[5]</a> Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.<br><a href="https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf">[6]</a> Radford et al. (2018). Improving Language Understanding by Generative Pre-Training.<br><a href="https://arxiv.org/abs/1910.10683">[7]</a> Raffel et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.</div>

---

## Pretraining objectives

Transformers are pretrained on large unlabelled corpora before adaptation:

- **Masked language modelling**<sup class="cite"><a href="https://arxiv.org/abs/1810.04805">5</a></sup>: predict masked tokens from both sides, e.g. *"Time flies when you're [MASK] fun."*
- **Next-token prediction**<sup class="cite"><a href="https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf">6</a></sup>: predict the next token from left context only.
- **Next-sentence prediction** (original BERT): is sentence B the real continuation or a random alternative?

<figure>
<img src="assets/08/pretraining_objectives.svg" alt="Three panels: masked language modelling with encoder, next-token prediction with causal decoder, and next-sentence prediction" style="width:70%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1810.04805">[5]</a> Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.<br><a href="https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf">[6]</a> Radford et al. (2018). Improving Language Understanding by Generative Pre-Training.</div>

---

## Instruction tuning

- Pretrained language models predict text; **instruction tuning** teaches them to follow a prompt.
- Training examples pair an **instruction** (plus optional input) with a desired **response**.
- Fine-tuning on these pairs aligns the model's output format and behaviour with user intent.<sup class="cite"><a href="https://arxiv.org/abs/2203.02155">8</a></sup>
- Multimodal foundation models apply the same instruction–response recipe across modalities.<sup class="cite"><a href="https://arxiv.org/abs/2309.10020">21</a></sup>

<div class="callout">
<b>Prompt template:</b> instruction + optional input → model → response.
</div>

<div class="refs"><a href="https://arxiv.org/abs/2203.02155">[8]</a> Ouyang et al. (2022). Training Language Models to Follow Instructions with Human Feedback.<br><a href="https://arxiv.org/abs/2309.10020">[21]</a> Li et al. (2023). Multimodal Foundation Models: From Specialists to General-Purpose Assistants.</div>

---

## In-context learning

- Provide a **few-shot prompt** with examples at inference time; the model completes the pattern.
- No weight updates are needed: the model is frozen and the context carries the task.

<figure>
<img src="assets/08/instruction_in_context.svg" alt="Left: instruction tuning fine-tunes a pretrained model on instruction-response pairs. Right: in-context learning conditions a frozen language model on a few-shot prompt" style="width:64%;height:auto;">
</figure>

- **Interpretation 1:** in-context learning behaves like few-shot learning.<sup class="cite"><a href="https://arxiv.org/abs/2005.14165">9</a></sup>
- **Interpretation 2:** the model's loss at different token indices depends on the context; **induction heads** may implement this copying/pattern completion.<sup class="cite"><a href="https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html">19</a></sup>

<div class="refs"><a href="https://arxiv.org/abs/2005.14165">[9]</a> Brown et al. (2020). Language Models are Few-Shot Learners.<br><a href="https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html">[19]</a> Olsson et al. (2022). In-context Learning and Induction Heads.<br><a href="https://arxiv.org/abs/2309.10020">[21]</a> Li et al. (2023). Multimodal Foundation Models: From Specialists to General-Purpose Assistants.</div>

---

## What about image data? Vision Transformer

- For the past decade CNNs dominated computer vision; self-attention is the natural alternative for modelling relationships.
- A Transformer needs a **sequence of tokens**.
- Using one pixel as one token is too expensive.
- **Solution:** split the image into patches; each patch becomes one token.

---

## Vision Transformer: token = patch

- Split the image into fixed-size patches, for example $16 \times 16$ pixels.
- Flatten each patch and project it linearly to a patch embedding.
- Prepend a learnable **[CLS]** token and add positional embeddings.
- Feed the sequence through a Transformer encoder; use the [CLS] output with an MLP head for classification.

<figure>
<img src="assets/08/vit_pipeline.svg" alt="An image is split into patches, flattened with a classification token, linearly projected with position embeddings, passed through a Transformer encoder, and classified with an MLP head" style="width:90%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2010.11929">[10]</a> Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.</div>

---

## ViT results and data scale

- When trained supervised on a very large dataset (about **300M images**, JFT-300M), ViT beats strong CNN baselines.<sup class="cite"><a href="https://arxiv.org/abs/2010.11929">10</a></sup>
- Pre-training on large datasets matters: with less data, CNNs remain competitive.
- Transfer to downstream tasks is strong once pre-trained at scale.

<div class="callout good">
ViT shows that a pure attention model can match or exceed convolutional networks in vision, provided it is trained on enough data.
</div>

<div class="refs"><a href="https://arxiv.org/abs/2010.11929">[10]</a> Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.</div>

---

## Inductive biases

- **CNN:** local receptive field, weight sharing, pooling/stride → invariance to small translations; strong vision priors.
- **RNN:** sequential state; processes one step at a time.
- **Transformer:** global attention from the first layer; fewer vision priors, more data-hungry, good scaling properties.

<figure>
<img src="assets/08/inductive_bias.svg" alt="Comparison of CNN local receptive field and weight sharing, RNN sequential state and Transformer global attention between all tokens" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2010.11929">[10]</a> Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.</div>

---

## Vision Transformers in different domains

- **Little data:** inductive bias is beneficial.
- The benefit of transfer learning increases with:
  - smaller dataset size,
  - models with less inductive bias.

<figure>
<img src="assets/08/transfer_vs_data.svg" alt="Schematic curves of CNN performance saturating with data while ViT crosses and wins in the large-data regime" style="width:72%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2203.01825">[20]</a> Matsoukas et al. (2022). What Makes Transfer Learning Work For Medical Images: Feature Reuse &amp; Other Factors.</div>

---

## Swin and ConvNeXt

- **Swin Transformer**<sup class="cite"><a href="https://arxiv.org/abs/2103.14030">11</a></sup>: attention within local shifted windows, then hierarchical patch merging for multi-scale features.
- **ConvNeXt**<sup class="cite"><a href="https://arxiv.org/abs/2201.03545">12</a></sup>: modernises ResNet-50 toward the Swin-T design; depthwise $7\times 7$ convolution, LayerNorm, GELU and inverted bottleneck.
- ConvNeXt outperforms Swin-T on ImageNet classification, MS-COCO detection and ADE20K segmentation.

<figure>
<img src="assets/08/swin_convnext.svg" alt="Swin Transformer uses local windows, shifted windows and hierarchical merging; ConvNeXt block uses depthwise 7 by 7 convolution, LayerNorm, 1 by 1 convolutions and GELU with a residual" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2103.14030">[11]</a> Liu et al. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.<br><a href="https://arxiv.org/abs/2201.03545">[12]</a> Liu et al. (2022). A ConvNet for the 2020s.</div>

---

## Transformers vs CNNs

| Transformers | CNNs |
|---|---|
| Model long-range dependencies from the first layer | Limited receptive field |
| Good scaling properties | Inherent inductive biases → convergence with less data |
| Data-hungry | Pooling/stride bring invariance to small translations |

<div class="callout">
The design space is not zero-sum: ConvNeXt imports Transformer-style choices into CNNs, while Swin imports convolutional locality and hierarchy into Transformers.
</div>

<div class="refs"><a href="https://arxiv.org/abs/2103.14030">[11]</a> Liu et al. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.<br><a href="https://arxiv.org/abs/2201.03545">[12]</a> Liu et al. (2022). A ConvNet for the 2020s.</div>

---

## Self-supervised ViT and emergent properties

- **MAE**<sup class="cite"><a href="https://arxiv.org/abs/2111.06377">13</a></sup>: mask most image patches and reconstruct them; no labels required.
- **DINO**<sup class="cite"><a href="https://arxiv.org/abs/2104.14294">14</a></sup>: self-distillation between two augmented views; attention maps focus on objects.
- Emergent properties: models can suddenly perform tasks they were not trained for, such as semantic segmentation and object-focused attention.<sup class="cite"><a href="https://arxiv.org/abs/2104.14294">14</a></sup>

<figure>
<img src="assets/08/self_supervised_vit.svg" alt="Left: masked autoencoding hides patches and reconstructs them. Right: DINO matches two augmented views and produces attention maps" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2111.06377">[13]</a> He et al. (2022). Masked Autoencoders Are Scalable Vision Learners.<br><a href="https://arxiv.org/abs/2104.14294">[14]</a> Caron et al. (2021). Emerging Properties in Self-Supervised Vision Transformers.</div>

---

## Multi-modal foundation models

- **Modality-specific encoders** process images, text, audio or video.
- **Fusion** aligns modalities with linear projections, cross-attention or gated modules.
- The same Transformer backbone can serve multiple modalities and support general-purpose assistants.<sup class="cite"><a href="https://arxiv.org/abs/2309.10020">21</a></sup>

<figure>
<img src="assets/08/multimodal_transformer.svg" alt="Image, text and audio encoders feed a fusion module, which feeds a language model that produces text output" style="width:74%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2309.10020">[21]</a> Li et al. (2023). Multimodal Foundation Models: From Specialists to General-Purpose Assistants.</div>

---

## Examples: Flamingo, Perceiver and vision-language models

- **Flamingo**<sup class="cite"><a href="https://arxiv.org/abs/2204.14198">15</a></sup>: vision encoder + Perceiver Resampler; gated cross-attention inserts vision features into a frozen language model for few-shot tasks.
- **Perceiver**<sup class="cite"><a href="https://arxiv.org/abs/2103.03206">16</a></sup>: a latent array attends iteratively to inputs, handling images, text and audio with a small latent bottleneck.
- **Vision-language model**<sup class="cite"><a href="https://arxiv.org/abs/2304.08485">17</a></sup>: a vision encoder and projection map image tokens into a language model's embedding space.

<figure>
<img src="assets/08/multimodal_examples.svg" alt="Three panels showing Flamingo with vision encoder, Perceiver Resampler and frozen language model; Perceiver latent array with iterative cross-attention; and a vision-language model with projection and language model" style="width:60%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2204.14198">[15]</a> Alayrac et al. (2022). Flamingo: a Visual Language Model for Few-Shot Learning.<br><a href="https://arxiv.org/abs/2103.03206">[16]</a> Jaegle et al. (2021). Perceiver: General Perception with Iterative Attention.<br><a href="https://arxiv.org/abs/2304.08485">[17]</a> Liu et al. (2023). Visual Instruction Tuning.</div>

---

## New material — placeholder

> **Placeholder — content:** add new Lecture 8 material here.

Suggested areas to slot in when ready:

- Generative multi-modal models and additional vision-language systems.
- Recent Transformer variants, scaling results or efficient attention.
- Extra worked examples and exercises.

---

## Summary and next lecture

**Key takeaways**

- Self-attention compares queries and keys, then combines values; multi-head attention learns several relations in parallel.
- A Transformer block combines attention, feed-forward layers, residual connections and layer normalization; positional encodings supply order.
- Encoder-only, decoder-only and encoder–decoder variants serve different tasks.
- ViT turns images into patch tokens; Swin adds locality and hierarchy; ConvNeXt modernises CNNs.
- Self-supervised ViT (MAE, DINO) learns representations without labels; multi-modal Transformers connect vision, language and audio.

**Next:** Lecture 9 — Autoencoders.

<div class="refs">Reading: <a href="https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html">Dive into Deep Learning — Attention Mechanisms and Transformers</a>.</div>
