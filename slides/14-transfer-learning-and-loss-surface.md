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

# Transfer Learning and Loss Surface

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 14 · 19 March*

Kristoffer Wickstrøm

---

## Lecture outline

- Optimization background: learning rates, preprocessing and optimizers
- Transfer learning and domain adaptation
- Self-supervised pretraining
- Loss surfaces of deep networks
- Generalization: bounds, overfitting and implicit bias

---

## Optimization: learning rate and schedules

The learning rate controls step size in gradient-based optimization:

- Too large: loss oscillates or diverges.
- Too small: training is slow and may get stuck on flat regions.
- A good schedule often starts larger and decays over training.

Common decay strategies:

- **Step decay:** reduce the learning rate by a factor every few epochs.
- **Exponential decay:** multiply the rate by a decaying exponential over time.
- **Multiplicative decay:** divide by a factor that grows linearly with time.
- **Warmup** is often used in modern transformer training to avoid early instability.

Always inspect training and validation loss curves; the best schedule depends on batch size, architecture and optimizer.

---

## Preprocessing and stochastic gradient descent

Input shifting and scaling make optimization easier:

- Shift inputs to have zero mean over the dataset.
- Scale inputs to unit variance.
- Decorrelate inputs, for example with PCA.
- Apply the same preprocessing consistently to training, validation and test data.

**Stochastic gradient descent**:

- Datasets contain redundant examples, so the full gradient is expensive and unnecessary.
- Mini-batch SGD estimates the gradient from a small random subset.
- Batch gradient descent uses the full dataset; online SGD updates from one example at a time.
- Stochasticity can help escape shallow regions and makes each update cheap.

---

## Momentum and adaptive optimizers

**SGD with momentum** accumulates a velocity term:

- Smooths noisy gradients and accelerates movement along consistent directions.
- **Nesterov momentum** looks ahead at the gradient at the extrapolated position, reducing overshoot.

**Adaptive methods** adjust the learning rate per parameter:

- **Adagrad**<sup class="cite"><a href="https://jmlr.org/papers/v12/duchi11a.html">2</a></sup>: accumulates squared gradients per dimension and reduces the rate for frequently changing parameters. It can suffer from “dying dimensions” as the accumulated denominator grows without bound.
- **RMSprop:** replaces the full accumulation with a running average of recent squared gradients.
- **Adadelta**<sup class="cite"><a href="https://arxiv.org/abs/1212.5701">3</a></sup>: removes the learning rate using accumulated update information with consistent units.
- **Adam**<sup class="cite"><a href="https://arxiv.org/abs/1412.6980">1</a></sup>: combines momentum with adaptive scaling using exponential moving averages of gradients and squared gradients, with bias correction. It is a common default choice.

<div class="refs"><a href="https://arxiv.org/abs/1412.6980">[1]</a> Kingma &amp; Ba (2015). Adam: A Method for Stochastic Optimization.<br><a href="https://jmlr.org/papers/v12/duchi11a.html">[2]</a> Duchi, Hazan &amp; Singer (2011). Adaptive Subgradient Methods for Online Learning and Stochastic Optimization.<br><a href="https://arxiv.org/abs/1212.5701">[3]</a> Zeiler (2012). ADADELTA: An Adaptive Learning Rate Method.</div>

---

## Second-order methods and optimizer choice

Second-order methods use curvature information, such as the Hessian:

- The Hessian describes local curvature and could give better step directions.
- Computing and inverting it is impractical for networks with millions of parameters.
- Hessian-free approximations<sup class="cite"><a href="https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf">14</a></sup> exist, but they add complexity and cost.

In practice:

- Adam is a strong default, especially for transformers and quickly getting a model training.
- SGD with momentum can generalize slightly differently and remains popular in computer vision.
- Adaptive methods can converge faster early but may not always generalize better.
- Compare optimizers on a validation split with the same data, architecture and evaluation protocol.

<div class="refs"><a href="https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf">[14]</a> Martens (2010). Deep Learning via Hessian-free Optimization.</div>

---

## Transfer learning basics

Transfer learning reuses representations learned on a large source dataset for a new target task:

- **Medium target dataset:** initialize a pretrained network and fine-tune its weights on the target data.
- **Small target dataset:** freeze the pretrained feature extractor and train a new classifier head on top.
- **Intermediate:** unfreeze only later layers, or use smaller learning rates for pretrained layers.
- **Layer choice:** early layers learn generic features (edges, textures) that transfer well; later layers are more task-specific and may need fine-tuning.
- **Domain shift:** when the target distribution differs from the source, performance can drop; domain adaptation methods try to align representations.

Pretraining is especially useful when labels are scarce but unlabelled data or related labelled data is available.

---

## Transfer and adaptation in this course

Examples from the exercises and course projects:

- **CT classification:** compare ResNet50<sup class="cite"><a href="https://arxiv.org/abs/1512.03385">4</a></sup> trained from scratch with a ResNet50 fine-tuned from pretrained DINO<sup class="cite"><a href="https://arxiv.org/abs/2104.14294">6</a></sup> weights. Pretraining usually improves convergence and validation accuracy, especially with limited labelled medical images.
- **News classification:** compare a Transformer trained from scratch with a pretrained BERT<sup class="cite"><a href="https://arxiv.org/abs/1810.04805">5</a></sup> model. Pretrained language representations reduce the data needed for good accuracy.
- **Domain adaptation SVHN to MNIST:** an SVHN-trained classifier drops on MNIST because the domains differ. ADDA<sup class="cite"><a href="https://arxiv.org/abs/1702.05464">7</a></sup> trains a target encoder with an adversarial discriminator that aligns target features with source features, initialized from the source encoder.
- **Self-supervised pretraining:** SimCLR<sup class="cite"><a href="https://arxiv.org/abs/2002.05709">8</a></sup>, SimSiam<sup class="cite"><a href="https://arxiv.org/abs/2011.10566">9</a></sup> and DeepCluster<sup class="cite"><a href="https://arxiv.org/abs/1805.00942">10</a></sup> learn features without labels and can be transferred to downstream tasks. They differ in how they construct positives and prevent collapse.

<div class="refs"><a href="https://arxiv.org/abs/1512.03385">[4]</a> He et al. (2016). Deep Residual Learning for Image Recognition. &middot; <a href="https://arxiv.org/abs/1810.04805">[5]</a> Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. &middot; <a href="https://arxiv.org/abs/2104.14294">[6]</a> Caron et al. (2021). Emerging Properties in Self-Supervised Vision Transformers. &middot; <a href="https://arxiv.org/abs/1702.05464">[7]</a> Tzeng et al. (2017). Adversarial Discriminative Domain Adaptation. &middot; <a href="https://arxiv.org/abs/2002.05709">[8]</a> Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. &middot; <a href="https://arxiv.org/abs/2011.10566">[9]</a> Chen &amp; He (2021). Exploring Simple Siamese Representation Learning. &middot; <a href="https://arxiv.org/abs/1805.00942">[10]</a> Caron et al. (2018). Deep Clustering for Unsupervised Learning of Visual Features.</div>

---

## Loss surfaces

Deep networks are highly non-convex, with many local minima and saddle points. Why does gradient descent still find good solutions?

Intuition from high-dimensional landscapes:

- In low dimensions, local minima look dangerous; in very high dimensions, most critical points are saddle points or flat valleys.
- Many local minima are close in loss value to the global minimum, so reaching a good one is sufficient.
- Over-parameterization creates many paths and smooths the landscape.
- Visualizations<sup class="cite"><a href="https://arxiv.org/abs/1712.09913">11</a></sup> show that skip connections smooth the loss surface and make optimization easier.
- Wider layers and appropriate batch sizes also affect sharpness and trainability.
- The optimizer itself can carry an implicit bias toward particular solutions.

<div class="refs"><a href="https://arxiv.org/abs/1712.09913">[11]</a> Li et al. (2018). Visualizing the Loss Landscape of Neural Nets.</div>

The question of why gradient descent generalizes is still an active research area, not a solved theorem.

---

## Generalization

The goal is to minimize **expected risk** on unseen data, not just training error:

- **Overfitting:** training error keeps falling while validation error rises.
- **Underfitting:** both training and validation error are high.
- The train–validation gap measures overfitting, but the test set must remain untouched until final evaluation.

Classical generalization theory:

- **VC dimension** measures the capacity of a hypothesis class by the largest set of points it can shatter.
- Classical bounds combine training error, hypothesis complexity and the size of the training set.
- Shattering: a hypothesis class shatters a set of points if it can realize every possible labelling of those points. Linear classifiers in two dimensions have VC dimension 3.
- These bounds are loose for deep networks: networks can fit random labels<sup class="cite"><a href="https://arxiv.org/abs/1611.03530">12</a></sup>, yet generalize well on real data.

Tighter validation-based bounds and implicit-bias analyses<sup class="cite"><a href="https://arxiv.org/abs/1710.05468">13</a></sup> try to explain this gap; understanding deep generalization remains open.

<div class="refs"><a href="https://arxiv.org/abs/1611.03530">[12]</a> Zhang et al. (2017). Understanding Deep Learning Requires Rethinking Generalization.<br><a href="https://arxiv.org/abs/1710.05468">[13]</a> Kawaguchi, Kaelbling &amp; Bengio (2022). Generalization in Deep Learning.</div>

---

## Summary and next lecture

**Key takeaways**

- Learning rate schedules, input preprocessing, momentum and adaptive optimizers determine how effectively gradient descent trains deep networks.
- Transfer learning reuses pretrained representations through fine-tuning or feature extraction; domain adaptation addresses distribution shift.
- Deep loss surfaces are non-convex but high-dimensional and often dominated by saddle points and flat regions; skip connections and width smooth optimization.
- Generalization is about expected risk, not training error; VC-style bounds are loose for deep networks and validation-based or implicit-bias views remain active research.

**Next:** Lecture 15 — Repetition and exam preparation.

<div class="refs">Reading: <a href="https://d2l.ai/chapter_optimization/index.html">Dive into Deep Learning — Optimization</a>; <a href="https://arxiv.org/abs/1712.09913">Li et al. (2018)</a>; <a href="https://arxiv.org/abs/1611.03530">Zhang et al. (2017)</a>; <a href="https://arxiv.org/abs/1710.05468">Kawaguchi et al. (2022)</a>.</div>
