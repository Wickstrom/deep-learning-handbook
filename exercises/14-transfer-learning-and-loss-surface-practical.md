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

# Practical exercises

**Transfer Learning and Loss Surface**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 14*

---

## Practical 1 — Self-supervised de-shuffling

**Scenario:** each image in `DataShuffled.npz` is divided into four quarters that have been randomly permuted. The permutation vector is known for some images. Design a model that takes a shuffled image as input and predicts the permutation vector to de-shuffle the image.

**Tasks:**

1. Design a deep learning model for this task. As a suggestion, a VGG-11 with BatchNorm after the convolutional layers is a good start. Explain why.
2. Implement and train your model. Do not use pretrained weights or fine-tuning; prebuilt models from libraries such as Torchvision are allowed.
3. Aim for at least 60% of images correctly de-shuffled.
4. Report image-level accuracy (fraction of images correctly de-shuffled) and quarter-level accuracy (fraction of quarters assigned to the correct position).

<div class="callout">

The data files `DataShuffled.npz` and `DataNormal.npz` are distributed with the course exercise material; they are not part of this handbook repository.

</div>

---

## Practical 1 (cont.) — Feature transfer with kNN

**Tasks:**

5. Send the labeled classification dataset `DataNormal.npz` through the feature extractor of your de-shuffling network (remove the permutation prediction head) to extract features.
6. Train a $k=3$ nearest-neighbor classifier on top of these features and report its accuracy.
7. Compare with:
   - a nearest-neighbor classifier on the raw input space;
   - a nearest-neighbor classifier on features from the same architecture with randomly initialized weights.
8. Discuss the results. Argue whether the de-shuffling approach can be useful in other settings.

You may use `sklearn.neighbors.KNeighborsClassifier`.

---

## Practical 2 — Contrastive and clustering SSL methods

**Tasks:**

1. Briefly explain SimCLR, SimSiam and DeepCluster. Highlight their strengths and weaknesses.
2. Choose **one** method and implement it using the same encoder architecture as in Practical 1.
3. Train it on the de-shuffled images from `DataShuffled.npz` (de-shuffle using the provided helper function).
4. Repeat the feature-transfer comparison from Practical 1 using the encoder trained with your chosen method.
5. Compare and discuss the results.

---

## Practical 3 — Domain adaptation: SVHN to MNIST

**Given:** labeled SVHN images of house numbers and unlabeled MNIST images of handwritten digits. Train a classifier on SVHN that can classify MNIST. Hint: SVHN labels range from 1 to 10; label 10 corresponds to digit 0 in the images. Mapping 10 to 0 simplifies the task.

**Tasks:**

1. Implement and train a wide LeNet-5 network to classify SVHN: two convolutional layers with $5\times5$ filters, stride 1 and no padding, two $2\times2$ max-pooling layers with stride 2, and two fully connected layers with ReLU activations.
2. Use the SVHN-trained network directly to classify MNIST. Report the achieved accuracy.

---

## Practical 3 (cont.) — Training the ADDA target encoder

**Tasks:**

3. Train a target feature extractor by aligning its features with the source feature extractor using a discriminator.
   - Use the source encoder (from Practical 3, Task 1 without the output layer) as the source feature extractor.
   - Both feature extractors should have identical architectures. Initialise the target feature extractor with the source weights.
   - Use a discriminator with two layers of 500 units each, ReLU nonlinearities and a final output layer.
4. Test the learned feature extractor followed by the source classifier on MNIST. Compare with the result without domain adaptation.

<div class="callout">

Training adversarial domain adaptation can be challenging.

</div>

---

## Note — Scope of the exercise

<div class="callout">

The exercise bank does not include exercises on loss surfaces, generalisation bounds, VC dimension or shattering.

</div>
