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

**Initialization, Dropout, Batch Normalization and Data Augmentation**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 13*

---

## Understanding 1 — Weight initialization

1. Describe the importance of random initialization in deep learning.
2. Derive **He initialization**, stating and discussing its underlying assumptions and their reasonableness.
3. Discuss how He initialization differs from **Xavier initialization**.
4. Explain which activation functions each initialization is intended for.

---

## Understanding 2 — Dropout and Bayesian deep learning

1. Explain Dropout and why it acts as a regularizer.
2. Explain the role of Dropout in Bayesian deep learning.
3. Describe how Monte Carlo Dropout produces predictive uncertainty at test time.
4. Explain the difference between Dropout during training and during standard evaluation.

---

## Understanding 3 — Batch normalization

1. Explain Batch Normalization and how it changes the training of a deep network.
2. Why is VGG-11 with Batch Normalization after the convolutional layers a good starting point for the provided $96\times96$ image-classification task?
3. Discuss the learnable scale and shift parameters and the difference between training and evaluation behaviour.

---

## Practical 1 — VGG-11 with Batch Normalization

Train a VGG-11 classifier **from scratch** on the provided plane, ship and truck dataset.

- Data: 1500 labeled colour images of size $96\times96$ for training; 2400 labeled images for validation.
- Classes: plane, ship and truck.
- The data is stored in NumPy `.npz` arrays: images in `training_data['a']` and labels in `training_data['b']`.
- Use VGG-11 (column A of Table 1 in Simonyan and Zisserman) with Batch Normalization after the convolutional layers.
- Do **not** use pretrained weights or a premade Torchvision VGG model.

**Tasks:**

1. Explain why this architecture is a good starting point for the dataset.
2. Train the model on the training split and evaluate it on the validation split.
3. Report training and validation accuracy and discuss the results.

---

## Practical 2 — Dropout in VGG-11

Include Dropout with rate $0.5$ after each of the two layers that contain 4096 filters in the VGG-11 model from Practical 1.

- Train the modified model on the same data.
- Compare training and validation performance with the model without Dropout.
- Discuss the results and whether Dropout improves generalization.

---

## Practical 3 — Dropout in FCN-32s

Include Dropout with rate $0.5$ after each of the two layers that contain 4096 filters in the FCN-32s segmentation network from Lecture 4.

- Train the modified network on the segmentation data.
- Compare the segmentation results with the FCN-32s model without Dropout.
- Discuss the effect of Dropout in the fully convolutional setting.

<div class="callout">

The provided exercise bank contains no exercise on data augmentation.

</div>
