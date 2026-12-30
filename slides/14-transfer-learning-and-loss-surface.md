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

- Optimization: learning rates, preprocessing and adaptive optimizers
- Transfer learning and domain adaptation
- Self-supervised and vision-language pretraining
- Loss surfaces of deep networks
- Generalization: bounds, overfitting and implicit bias

---

## Gradient descent and the learning rate

- Update along the negative gradient: $\theta \leftarrow \theta - \gamma \nabla_\theta J(\theta)$.
- The learning rate $\gamma$ sets the step size: too large overshoots or diverges, too small is slow.
- Steepest descent is not necessarily aimed at the minimum; curvature bends the path.
- Anneal the learning rate over training instead of keeping it fixed.<sup class="cite"><a href="https://link.springer.com/chapter/10.1007/3-540-49430-8_2">15</a></sup>

<figure>
<img src="assets/14/gradient_descent.svg" alt="Three panels comparing gradient descent with too large, well chosen and too small learning rates" style="width:90%;height:auto;">
</figure>

<div class="refs"><a href="https://link.springer.com/chapter/10.1007/3-540-49430-8_2">[15]</a> LeCun et al. (1998). Efficient BackProp.</div>

---

## Learning-rate schedules

- **Step decay:** reduce $\gamma$ by a factor (often half) every few epochs.
- **Exponential decay:** $\gamma_t = \gamma_0 e^{-kt}$, with $\gamma_0$ and $k$ as hyperparameters.
- **Multiplicative decay:** $\gamma_t = \gamma_0 / (1 + kt)$.
- Warmup is often used in modern transformer training; inspect training and validation curves.

<figure>
<img src="assets/14/learning_rate_schedules.svg" alt="Step decay drops the learning rate in steps, exponential decay falls smoothly, and multiplicative decay falls more slowly over epochs" style="width:78%;height:auto;">
</figure>

<div class="refs"><a href="https://link.springer.com/chapter/10.1007/3-540-49430-8_2">[15]</a> LeCun et al. (1998). Efficient BackProp.</div>

---

## Preprocessing inputs

- **Shift** inputs to zero mean over the dataset.
- **Scale** inputs to unit variance.
- **Decorrelate** inputs, for example with PCA or whitening.
- Apply the same training-set statistics to validation and test data.

<figure>
<img src="assets/14/preprocessing.svg" alt="Scatter plots showing raw shifted and stretched inputs, zero-mean unit-variance inputs, and decorrelated inputs" style="width:90%;height:auto;">
</figure>

<div class="refs"><a href="https://link.springer.com/chapter/10.1007/3-540-49430-8_2">[15]</a> LeCun et al. (1998). Efficient BackProp.</div>

---

## Stochastic gradient descent

- Datasets are redundant: many examples produce similar gradients.
- **Mini-batch SGD** estimates the gradient from a small random subset at each step.
- **Batch** gradient descent uses all data per step; **online** SGD uses one example at a time.
- Stochasticity makes updates cheap and can help escape shallow regions.

<figure>
<img src="assets/14/sgd_vs_batch.svg" alt="Batch gradient descent takes smooth expensive steps to the minimum, while mini-batch SGD takes noisy cheap steps" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://link.springer.com/chapter/10.1007/3-540-49430-8_2">[15]</a> LeCun et al. (1998). Efficient BackProp.</div>

---

## Second-order methods and curvature

- The **Hessian** $H_f(\theta)$ describes local curvature.
- Newton step: $\theta \leftarrow \theta - [H_f(\theta)]^{-1}\nabla f(\theta)$.
- Computing and inverting the Hessian is impractical for millions of parameters.
- **Hessian-free** approximations exist but add complexity and cost.<sup class="cite"><a href="https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf">14</a></sup>

<figure>
<img src="assets/14/second_order_curvature.svg" alt="A gradient step crosses the steep walls of an elongated valley while a Newton step moves toward the minimum using curvature" style="width:82%;height:auto;">
</figure>

<div class="refs"><a href="https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf">[14]</a> Martens (2010). Deep Learning via Hessian-free Optimization.</div>

---

## Momentum and Nesterov acceleration

- **Momentum** accumulates a velocity: $v_t = \mu v_{t-1} + g_t$, then steps along $v_t$.<sup class="cite"><a href="https://proceedings.mlr.press/v28/sutskever13.html">17</a></sup>
- Smooths noisy mini-batch gradients and accelerates movement along consistent directions.
- **Nesterov momentum** evaluates the gradient at a look-ahead point, reducing overshoot.

<figure>
<img src="assets/14/momentum.svg" alt="Plain SGD zig-zags across a valley while momentum and Nesterov follow a smoother path with velocity and look-ahead arrows" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://proceedings.mlr.press/v28/sutskever13.html">[17]</a> Sutskever et al. (2013). On the Importance of Initialization and Momentum in Deep Learning.</div>

---

## Adaptive learning rates

- **Adagrad** adapts the rate per dimension by accumulating squared gradients; it can suffer from dying dimensions.<sup class="cite"><a href="https://jmlr.org/papers/v12/duchi11a.html">2</a></sup>
- **RMSprop** uses a running average of recent squared gradients instead of all history.<sup class="cite"><a href="https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf">16</a></sup>
- **Adadelta** tracks gradients and updates to remove the learning rate, matching the units of $\theta$.<sup class="cite"><a href="https://arxiv.org/abs/1212.5701">3</a></sup>

<figure>
<img src="assets/14/adaptive_optimizers.svg" alt="Cards comparing Adagrad, RMSprop and Adadelta with update rules, memory behaviour and trade-offs" style="width:92%;height:auto;">
</figure>

<div class="refs"><a href="https://jmlr.org/papers/v12/duchi11a.html">[2]</a> Duchi, Hazan &amp; Singer (2011). Adaptive Subgradient Methods for Online Learning and Stochastic Optimization. &middot; <a href="https://arxiv.org/abs/1212.5701">[3]</a> Zeiler (2012). ADADELTA: An Adaptive Learning Rate Method. &middot; <a href="https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf">[16]</a> Tieleman &amp; Hinton (2012). RMSprop.</div>

---

<!-- _class: compact -->

## Adam: adaptive moment estimation

- Keeps exponential moving averages of the gradient $m_t$ and squared gradient $v_t$.<sup class="cite"><a href="https://arxiv.org/abs/1412.6980">1</a></sup>
- Bias correction: $\hat m_t = m_t / (1-\beta_1^t)$ and $\hat v_t = v_t / (1-\beta_2^t)$.
- Update: $\theta_{t+1} = \theta_t - \eta \, \hat m_t / (\sqrt{\hat v_t} + \epsilon)$.
- Combines momentum with per-parameter scaling; a common default optimizer.

<figure>
<img src="assets/14/adam_flow.svg" alt="Adam flow from gradient to first and second moments, bias correction and the final parameter update" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1412.6980">[1]</a> Kingma &amp; Ba (2015). Adam: A Method for Stochastic Optimization.</div>

---

<!-- _class: compact -->

## Comparing optimizer dynamics

- SGD zig-zags slowly across ill-conditioned valleys; momentum smooths progress.<sup class="cite"><a href="https://proceedings.mlr.press/v28/sutskever13.html">17</a></sup>
- Adaptive methods rescale updates per direction; trajectories depend on the problem geometry.
- Compare optimizers on a validation split with the same data, architecture and evaluation protocol.
- Several optimizers are used in practice; adaptive rates are beneficial and Adam is a common default.<sup class="cite"><a href="https://arxiv.org/abs/1412.6980">1</a></sup>

<figure>
<img src="assets/14/optimizer_paths.svg" alt="Schematic optimizer trajectories for SGD, momentum, Adagrad and Adam on the same loss contours" style="width:84%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1412.6980">[1]</a> Kingma &amp; Ba (2015). Adam: A Method for Stochastic Optimization. &middot; <a href="https://proceedings.mlr.press/v28/sutskever13.html">[17]</a> Sutskever et al. (2013). On the Importance of Initialization and Momentum in Deep Learning.</div>

---

## Transfer learning basics

- Reuse representations learned on a large **source** task for a new **target** task.
- **Medium target dataset:** initialise from pretrained weights and fine-tune.<sup class="cite"><a href="https://arxiv.org/abs/1411.1792">20</a></sup>
- **Small target dataset:** freeze the feature extractor and train a new classifier head.
- Early layers learn generic features that transfer well; later layers are more task-specific.

<figure>
<img src="assets/14/transfer_learning.svg" alt="A large labelled source dataset trains a network whose weights are transferred to an adapted network for a smaller target dataset" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1411.1792">[20]</a> Yosinski et al. (2014). How Transferable Are Features in Deep Neural Networks?</div>

---

## Fine-tuning versus feature extraction

- Full **fine-tuning** updates all pretrained layers, often with a smaller learning rate.
- **Feature extraction** freezes the encoder and trains only the new head.
- Intermediate options: unfreeze only later layers or use layer-wise learning rates.
- The benefit of pretraining is largest when the target dataset is small.

<figure>
<img src="assets/14/finetune_vs_freeze.svg" alt="Top row shows a pretrained network fine-tuned with a new head; bottom row shows a frozen encoder with only a new classifier head trained" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1411.1792">[20]</a> Yosinski et al. (2014). How Transferable Are Features in Deep Neural Networks?</div>

---

## Domain shift and domain adaptation

- A source-trained classifier degrades when the target distribution differs from the source.<sup class="cite"><a href="https://arxiv.org/abs/1702.05464">7</a></sup>
- **ADDA** initialises a target encoder from the source encoder and aligns features adversarially.
- A discriminator distinguishes source from target features; the target encoder learns to fool it.
- The source encoder and classifier remain fixed, preserving source semantics.

<figure>
<img src="assets/14/domain_adaptation.svg" alt="Left shows a source decision boundary failing on shifted target data; right shows ADDA with a frozen source encoder, target encoder and adversarial discriminator" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1702.05464">[7]</a> Tzeng et al. (2017). Adversarial Discriminative Domain Adaptation.</div>

---

## Transfer and adaptation in this course

Examples from the exercises and course projects:

- **CT classification:** compare ResNet50<sup class="cite"><a href="https://arxiv.org/abs/1512.03385">4</a></sup> trained from scratch with a ResNet50 fine-tuned from pretrained DINO<sup class="cite"><a href="https://arxiv.org/abs/2104.14294">6</a></sup> weights. Pretraining usually improves convergence and validation accuracy, especially with limited labelled medical images.
- **News classification:** compare a Transformer trained from scratch with a pretrained BERT<sup class="cite"><a href="https://arxiv.org/abs/1810.04805">5</a></sup> model. Pretrained language representations reduce the data needed for good accuracy.
- **Domain adaptation SVHN to MNIST:** an SVHN-trained classifier drops on MNIST because the domains differ. ADDA<sup class="cite"><a href="https://arxiv.org/abs/1702.05464">7</a></sup> trains a target encoder with an adversarial discriminator that aligns target features with source features, initialized from the source encoder.
- **Self-supervised pretraining:** SimCLR<sup class="cite"><a href="https://arxiv.org/abs/2002.05709">8</a></sup>, SimSiam<sup class="cite"><a href="https://arxiv.org/abs/2011.10566">9</a></sup> and DeepCluster<sup class="cite"><a href="https://arxiv.org/abs/1805.00942">10</a></sup> learn features without labels and can be transferred to downstream tasks. They differ in how they construct positives and prevent collapse.

<div class="refs"><a href="https://arxiv.org/abs/1512.03385">[4]</a> He et al. (2016). Deep Residual Learning for Image Recognition. &middot; <a href="https://arxiv.org/abs/1810.04805">[5]</a> Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. &middot; <a href="https://arxiv.org/abs/2104.14294">[6]</a> Caron et al. (2021). Emerging Properties in Self-Supervised Vision Transformers. &middot; <a href="https://arxiv.org/abs/1702.05464">[7]</a> Tzeng et al. (2017). Adversarial Discriminative Domain Adaptation. &middot; <a href="https://arxiv.org/abs/2002.05709">[8]</a> Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. &middot; <a href="https://arxiv.org/abs/2011.10566">[9]</a> Chen &amp; He (2021). Exploring Simple Siamese Representation Learning. &middot; <a href="https://arxiv.org/abs/1805.00942">[10]</a> Caron et al. (2018). Deep Clustering for Unsupervised Learning of Visual Features.</div>

---

## Self-supervised pretraining

- Labels are expensive; unlabelled images, text and audio are abundant.
- Define a **pretext task** and generate supervisions from the data itself.
- Contrast, reconstruct or cluster to learn transferable representations.<sup class="cite"><a href="https://arxiv.org/abs/2002.05709">8</a></sup>
- Adapt with a linear probe on frozen features or fine-tune the whole encoder.<sup class="cite"><a href="https://arxiv.org/abs/2104.14294">6</a></sup>

<figure>
<img src="assets/14/ssl_pretraining.svg" alt="Unlabelled data goes through a pretext task to train an encoder, which is then adapted with a linear probe or fine-tuning using a few labels" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2002.05709">[8]</a> Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. &middot; <a href="https://arxiv.org/abs/2104.14294">[6]</a> Caron et al. (2021). Emerging Properties in Self-Supervised Vision Transformers.</div>

---

## Contrastive representation learning

- An anchor and its augmented views form **positives**; other examples in the batch are **negatives**.
- Pull positives together and push negatives apart on the embedding sphere.
- **InfoNCE / NT-Xent** contrasts cosine similarities with a temperature.<sup class="cite"><a href="https://arxiv.org/abs/1807.03748">23</a></sup><sup class="cite"><a href="https://arxiv.org/abs/2002.05709">8</a></sup>
- The objective trades off **alignment** (similar positives) and **uniformity** (spread embeddings).<sup class="cite"><a href="https://arxiv.org/abs/2005.10242">22</a></sup>

<figure>
<img src="assets/14/contrastive_learning.svg" alt="Left shows an anchor with two augmented positive views and other images as negatives; right shows a batch similarity matrix with a positive diagonal" style="width:84%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2002.05709">[8]</a> Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. &middot; <a href="https://arxiv.org/abs/2005.10242">[22]</a> Wang &amp; Isola (2020). Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere. &middot; <a href="https://arxiv.org/abs/1807.03748">[23]</a> van den Oord, Li &amp; Vinyals (2018). Representation Learning with Contrastive Predictive Coding.</div>

---

## SimCLR, SimSiam and DeepCluster

- **SimCLR:** two augmentations of an image are positives; other batch images are negatives; projection head and NT-Xent loss.<sup class="cite"><a href="https://arxiv.org/abs/2002.05709">8</a></sup>
- **SimSiam:** shared encoder and predictor with a stop-gradient on one branch, no negatives needed.<sup class="cite"><a href="https://arxiv.org/abs/2011.10566">9</a></sup>
- **DeepCluster:** k-means on features creates pseudo-labels; train, re-cluster and iterate.<sup class="cite"><a href="https://arxiv.org/abs/1805.00942">10</a></sup>

<figure>
<img src="assets/14/ssl_methods.svg" alt="Cards illustrating SimCLR, SimSiam and DeepCluster pipelines and their key mechanisms" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2002.05709">[8]</a> Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. &middot; <a href="https://arxiv.org/abs/2011.10566">[9]</a> Chen &amp; He (2021). Exploring Simple Siamese Representation Learning. &middot; <a href="https://arxiv.org/abs/1805.00942">[10]</a> Caron et al. (2018). Deep Clustering for Unsupervised Learning of Visual Features.</div>

---

## CLIP: language supervision at scale

- Contrastive pretraining on hundreds of millions of image-text pairs collected from the web.<sup class="cite"><a href="https://arxiv.org/abs/2103.00020">21</a></sup>
- Image and text encoders map into a shared embedding space; an $N \times N$ cosine-similarity matrix couples a batch.
- Diagonal pairs are positives; off-diagonal pairs are negatives.
- **Zero-shot classification:** encode class prompts such as "a photo of a {class}" and pick the closest.

<figure>
<img src="assets/14/clip_pretraining.svg" alt="CLIP trains image and text encoders contrastively with a diagonal-positive similarity matrix, then classifies zero-shot by comparing an image with class prompts" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/2103.00020">[21]</a> Radford et al. (2021). Learning Transferable Visual Models from Natural Language Supervision.</div>

---

<!-- _class: compact -->

## Vision-language models and the modality gap

<div class="cols">
<div>

**What is observed**

- Image and text embeddings occupy separate regions of the joint space.
- The **modality gap** exists with random initialisation and after contrastive pretraining.<sup class="cite"><a href="https://arxiv.org/abs/2203.02053">27</a></sup>
- Deep embeddings concentrate in a narrow **cone**, and contrastive learning preserves the gap.

</div>
<div>

**Why it matters**

- Captions are sparse and focus on salient objects, producing an **object bias**.
- Alignment is difficult, so the loss concentrates on uniformity, which can enforce separation.<sup class="cite"><a href="https://arxiv.org/abs/2005.10242">22</a></sup>
- Information imbalance is proposed as a common cause; the effect of the gap on accuracy is still unclear.

</div>
</div>

<div class="refs"><a href="https://arxiv.org/abs/2203.02053">[27]</a> Liang et al. (2022). Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning. &middot; <a href="https://arxiv.org/abs/2005.10242">[22]</a> Wang &amp; Isola (2020). Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere.</div>

---

## Loss surfaces: why do deep networks still work?

- Deep networks are highly non-convex; the number of local minima grows with the number of parameters.
- In very high dimensions, most critical points are saddle points or flat valleys.
- Many local minima lie close in loss to the global minimum, so finding a good one is sufficient.<sup class="cite"><a href="https://proceedings.mlr.press/v38/choromanska15.html">18</a></sup>
- Empirical probes find smooth, nearly convex paths between solutions.<sup class="cite"><a href="https://arxiv.org/abs/1412.6544">19</a></sup>

<figure>
<img src="assets/14/loss_landscape_intuition.svg" alt="Left shows a wavy one-dimensional loss landscape with many minima; right sketches high-dimensional critical points as predominantly saddle points or local minima near the global minimum" style="width:82%;height:auto;">
</figure>

<div class="refs"><a href="https://proceedings.mlr.press/v38/choromanska15.html">[18]</a> Choromanska et al. (2015). The Loss Surfaces of Multilayer Networks. &middot; <a href="https://arxiv.org/abs/1412.6544">[19]</a> Goodfellow, Vinyals &amp; Saxe (2015). Qualitatively Characterizing Neural Network Optimization Problems.</div>

---

## Skip connections smooth the landscape

- Plain deep networks can produce sharp, chaotic landscapes that are hard to optimise.
- **Residual connections** make the landscape smoother and easier to traverse.<sup class="cite"><a href="https://arxiv.org/abs/1512.03385">4</a></sup>
- Controlled visualisations with filter normalisation show this effect clearly.<sup class="cite"><a href="https://arxiv.org/abs/1712.09913">11</a></sup>

<figure>
<img src="assets/14/skip_connections_loss.svg" alt="A plain deep network has a sharp chaotic loss landscape while a network with skip connections has a smooth bowl-like landscape" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1512.03385">[4]</a> He et al. (2016). Deep Residual Learning for Image Recognition. &middot; <a href="https://arxiv.org/abs/1712.09913">[11]</a> Li et al. (2018). Visualizing the Loss Landscape of Neural Nets.</div>

---

## Width, batch size and the landscape

- Wider layers give smoother loss landscapes and often better test error.<sup class="cite"><a href="https://arxiv.org/abs/1712.09913">11</a></sup>
- Larger batch sizes change the shape and sharpness of the landscape.
- Filter-normalised visualisations compare networks under the same parameter scaling.
- Architecture choices shape both optimisation and generalisation.

<figure>
<img src="assets/14/width_batch_loss.svg" alt="Narrow layers have rougher landscapes than wider layers, and the same network has a different landscape shape at batch size 128 and 8192" style="width:88%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1712.09913">[11]</a> Li et al. (2018). Visualizing the Loss Landscape of Neural Nets.</div>

---

## Generalisation and overfitting

- The goal is to minimise **expected risk** on unseen data, not training error.<sup class="cite"><a href="https://arxiv.org/abs/1710.05468">13</a></sup>
- **Overfitting:** training error keeps falling while validation error rises.
- **Underfitting:** both training and validation error stay high.
- Early stopping and regularisation trade capacity for generalisation; keep the test set untouched until final evaluation.

<figure>
<img src="assets/14/overfitting_curve.svg" alt="Training error keeps falling while validation error starts rising after the early stopping point" style="width:62%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1710.05468">[13]</a> Kawaguchi, Kaelbling &amp; Bengio (2022). Generalization in Deep Learning.</div>

---

## VC dimension and shattering

- A hypothesis class **shatters** $n$ points if it can realise all $2^n$ possible labellings.
- The **VC dimension** is the largest $n$ that can be shattered.
- Linear classifiers in two dimensions can shatter three points but not four: VC dimension $d+1 = 3$.
- VC dimension measures the expressive power, or capacity, of a hypothesis class.<sup class="cite"><a href="https://arxiv.org/abs/1710.05468">13</a></sup>

<figure>
<img src="assets/14/shattering.svg" alt="Eight panels show all possible two-class labellings of three points separated by linear boundaries" style="width:82%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1710.05468">[13]</a> Kawaguchi, Kaelbling &amp; Bengio (2022). Generalization in Deep Learning.</div>

---

## Traditional generalisation bounds

- Test error $\le$ training error $+$ model complexity $+$ finite-sample confidence.
- Higher capacity lowers training error but increases the complexity term.
- More data shrinks the confidence term.
- For deep networks these bounds are loose: capacity is enormous and training error is zero.<sup class="cite"><a href="https://arxiv.org/abs/1611.03530">12</a></sup>

<figure>
<img src="assets/14/generalization_bound.svg" alt="A generalisation bound splits test error into training error, model complexity and a finite-sample confidence term" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1611.03530">[12]</a> Zhang et al. (2017). Understanding Deep Learning Requires Rethinking Generalization.</div>

---

## Random labels break classical explanations

- Zhang et al. trained CIFAR-10 networks on **random labels**.<sup class="cite"><a href="https://arxiv.org/abs/1611.03530">12</a></sup>
- The network reaches near-zero training error on random labels, yet still generalises on true labels.
- Explicit regularisation cannot explain this behaviour.
- Memorisation capacity is not the whole story: generalisation needs rethinking.

<figure>
<img src="assets/14/random_labels.svg" alt="With true labels training error is near zero and test error around ten percent; with random labels training error is still near zero while test error rises to around ninety percent" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1611.03530">[12]</a> Zhang et al. (2017). Understanding Deep Learning Requires Rethinking Generalization.</div>

---

<!-- _class: compact -->

## Tighter bounds via a validation set

- With validation error $R_{\mathrm{val}}[f]$ and validation size $m_{\mathrm{val}}$, Kawaguchi et al. bound the test error:<sup class="cite"><a href="https://arxiv.org/abs/1710.05468">13</a></sup>

$$R[f] \le R_{\mathrm{val}}[f] + \frac{2C\ln(|\mathcal{F}_{\mathrm{val}}|/\delta)}{3m_{\mathrm{val}}} + \sqrt{\frac{2\gamma^2\ln(|\mathcal{F}_{\mathrm{val}}|/\delta)}{m_{\mathrm{val}}}}$$

- $C$ and $\gamma$ measure model quality (worst case $1$); smaller values give a tighter bound.
- Example: $m_{\mathrm{val}}=10{,}000$, $\delta=0.1$, $|\mathcal{F}_{\mathrm{val}}|=10^9$, $C=\gamma=1$; setting $\gamma=0.05$ tightens it.

<figure>
<img src="assets/14/validation_bound.svg" alt="A validation-based bound adds a model-quality term and a confidence term to validation error, with the MNIST and CIFAR-10 example values" style="width:78%;height:auto;">
</figure>

<div class="refs"><a href="https://arxiv.org/abs/1710.05468">[13]</a> Kawaguchi, Kaelbling &amp; Bengio (2022). Generalization in Deep Learning.</div>

---

<!-- _class: compact -->

## What about the optimizer?

- Gradient descent itself has an **implicit bias**: on separable data it converges to the max-margin SVM solution.<sup class="cite"><a href="https://jmlr.org/papers/v19/18-188.html">24</a></sup>
- But real settings are more complicated; gradient-free search can also generalise in over-parameterised settings.<sup class="cite"><a href="https://arxiv.org/abs/2202.01368">25</a></sup>
- Architecture and activation functions shape function complexity: random networks are not random functions.<sup class="cite"><a href="https://arxiv.org/abs/2403.02241">26</a></sup>
- Understanding generalisation in deep learning remains an active research area.

<figure>
<img src="assets/14/generalization_debate.svg" alt="Three cards summarising optimizer bias, loss landscape and architecture or activation bias as explanations for generalisation" style="width:86%;height:auto;">
</figure>

<div class="refs"><a href="https://jmlr.org/papers/v19/18-188.html">[24]</a> Soudry et al. (2018). The Implicit Bias of Gradient Descent on Separable Data. &middot; <a href="https://arxiv.org/abs/2202.01368">[25]</a> Chiang et al. (2023). Loss Landscapes Are All You Need. &middot; <a href="https://arxiv.org/abs/2403.02241">[26]</a> Teney et al. (2024). Neural Redshift: Random Networks Are Not Random Functions.</div>

---

## Summary and next lecture

**Key takeaways**

- Learning-rate schedules, input preprocessing, momentum and adaptive optimizers determine how effectively gradient descent trains deep networks.
- Transfer learning reuses pretrained representations through fine-tuning or feature extraction; domain adaptation addresses distribution shift.
- Self-supervised and vision-language pretraining learn transferable representations without manual labels; contrastive objectives align views and can leave a modality gap.
- Deep loss surfaces are non-convex but high-dimensional and dominated by saddle points and flat regions; skip connections and width smooth optimization.
- Generalisation is about expected risk, not training error; VC-style bounds are loose, validation-based bounds are tighter, and implicit-bias explanations remain an active research area.

**Next:** Lecture 15 — Repetition and exam preparation.

<div class="refs">Reading: <a href="https://d2l.ai/chapter_optimization/index.html">Dive into Deep Learning — Optimization</a>; <a href="https://arxiv.org/abs/1712.09913">Li et al. (2018)</a>; <a href="https://arxiv.org/abs/1611.03530">Zhang et al. (2017)</a>; <a href="https://arxiv.org/abs/1710.05468">Kawaguchi et al. (2022)</a>.</div>
