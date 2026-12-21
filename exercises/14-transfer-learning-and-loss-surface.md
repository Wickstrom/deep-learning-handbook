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

# Exercises

**Transfer Learning and Loss Surface**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 14*

---

## Understanding 1 — Pretrained weights

Compare training from scratch with using pretrained weights on the two course tasks:

1. **CT classification:** compare the ResNet50 trained from scratch (Lecture 4) with a ResNet50 fine-tuned from pretrained DINO weights (Practical 1 below).
2. **News classification:** compare the Transformer trained from scratch (Lecture 8) with a pretrained BERT model (Lecture 8).

What do you observe about training loss, validation accuracy and convergence speed? Discuss why pretrained representations help.

---

## Understanding 2 — Domain adaptation

A classifier is trained on labeled SVHN images and then applied directly to MNIST images.

1. Explain why the SVHN model performs significantly worse on MNIST even though both datasets contain digits.
2. In ADDA, a discriminator aligns target features with source features. Why is replacing the discriminator with a mean squared error loss between source and target features not a good idea?
3. What does adversarial feature alignment try to learn instead?

---

## Understanding 3 — Self-supervised transfer

1. Explain how self-supervised learning can be used in the context of transfer learning.
2. Explain the following self-supervised methods, and highlight their strengths and weaknesses:
   - **SimCLR**
   - **SimSiam**
   - **DeepCluster**

---

## Understanding 4 — Cross-entropy and regularization review

A binary neural classifier outputs a probability vector $\mathbf{z}=(z_0,z_1)\in\mathbb{R}^2$ and is trained against the one-hot label $\mathbf{y}=(1,0)$ for a single sample.

1. State the cross-entropy between $\mathbf{z}$ and $\mathbf{y}$ and show that it simplifies to the logarithm of a single term.
2. What can happen if $\mathbf{z}$ is not stochastic (does not define a valid probability distribution)?
3. For $N>0$ samples, give pseudo-code that computes the cross-entropy in $2N$ operations. Accessing a coordinate is not an operation, but a test is. Bonus: give a Python one-liner.
4. Restricting $\mathbf{z}$ to the probability simplex, compute

   $$\arg\min_{\mathbf{z}}\;\mathrm{CE}(\mathbf{z};\mathbf{y}), \qquad \arg\min_{\mathbf{z}}\;\mathrm{CE}(\mathbf{z};\mathbf{y})+\|\mathbf{z}\|_2^2, \qquad \arg\min_{\mathbf{z}}\;\mathrm{CE}(\mathbf{z};\mathbf{y})+\|\mathbf{z}\|_1.$$

5. Discuss the results of the previous question. How does the regularization change the optimum?

---

## Practical 1 — CT transfer with pretrained DINO ResNet50

Use the CT dataset from Lecture 4: 1000 labeled training images of size $1\times512\times512$, 156 validation images with pixel-wise labels, and 3 classes (background, liver, tumor). Clip intensities to $[-300,200]$.

1. Fine-tune a ResNet50 initialized with pretrained DINO weights on the 3-class CT classification task.
2. Stack the grayscale images channel-wise to create pseudo-RGB inputs, as required by the pretrained weights.
3. Plot training loss together with overall and class-wise validation accuracy.
4. Compare the results with training ResNet50 from scratch in Lecture 4. What do you observe?

---

## Practical 2 — ADDA domain adaptation

Use the SVHN and MNIST datasets and the scripts for loading both datasets.

- The SVHN labels range from 1 to 10; the label `10` corresponds to digit `0`. Remap the labels so that both datasets use classes 0–9.

**Tasks:**

1. Implement and train the provided wide LeNet-style classifier on the labeled SVHN data.
   - Architecture: two convolutional layers with $5\times5$ filters (20 and 50 filters), each followed by ReLU and $2\times2$ max pooling with stride 2, then fully connected layers $800 \to 500 \to 10$. No padding; conv stride 1.
2. Apply the trained SVHN classifier directly to MNIST and report the accuracy.

---

## Practical 2 — ADDA domain adaptation (continued)

3. Train a target feature extractor for MNIST using ADDA:
   - initialize the target extractor with the source extractor's weights;
   - use a discriminator with two hidden layers of 500 units and ReLU, followed by an output layer;
   - align the target features with the source features adversarially.
4. Evaluate the adapted target feature extractor followed by the source classifier on MNIST and compare with the result without adaptation.

<div class="callout">

Training adversarial domain adaptation can be challenging.

</div>

---

## Practical 3 — De-shuffling features

Each image in `DataShuffled.npz` is split into four quarters and randomly permuted. Permutation vectors are available for the labeled subset.

1. Design a model that predicts the correct permutation vector. A VGG-11 with Batch Normalization after the convolutional layers is a good starting point; explain why. Do not use pretrained weights.
2. Implement and train the model.
   - Report **image-level accuracy** (all four quarters correct).
   - Report **quarter-level accuracy** (each quarter assigned to the correct position).
   - Aim for at least 60% image-level accuracy.
3. Use the trained feature extractor (without the permutation head) on `DataNormal.npz`. Train a $k=3$ nearest-neighbour classifier on these features and compare its accuracy with:
   - a $k=3$ nearest-neighbour classifier on the raw input images;
   - a $k=3$ nearest-neighbour classifier on features from the same model with randomly initialized weights.
4. Discuss whether de-shuffling can be a useful pretraining tool in other settings.

---

## Practical 4 — Self-supervised method

Choose **one** of SimCLR, SimSiam or DeepCluster and implement it using the same encoder architecture as in Practical 3.

- Train the method on the de-shuffled images from `DataShuffled.npz`; use the provided de-shuffling helper.
- Repeat the nearest-neighbour comparison from Practical 3 using the encoder trained with your chosen self-supervised method.
- Compare the results and discuss the strengths and weaknesses of the method.

<div class="callout">

The provided exercise bank does not contain exercises on loss-landscape visualization, local minima, saddle points or VC/generalization bounds.

</div>
