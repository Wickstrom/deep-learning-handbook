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

**Transformers and Beyond**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 8*

---

## Practical 1 — Fine-tune a pretrained BERT classifier

**Tasks:**

1. Redo the news classification training from Lecture 7 using pretrained BERT weights available through HuggingFace.
2. Use the same 80/20 training/validation split.
3. Compare the training loss and validation accuracy with the model trained from scratch.
4. What do you observe?

---

## Practical 1 (cont.) — Layer representations and fewer layers

**Tasks:**

5. Extract representations from the last, second-to-last, third-to-last and fourth-to-last layer of your Transformer model. Apply dimensionality reduction and plot a 2D visualization for each layer. What do you observe?
6. Train a smaller version of the model with fewer layers.
7. Compare training and validation accuracy, and computational efficiency (e.g. training time or inference speed) with the original model.
8. Discuss the trade-offs between model size and performance.

---

## Practical 2 — ResNet50 on CT images from scratch

**Dataset:** 1,000 labeled CT images ($1\times512\times512$) with three classes: background, liver and tumor. 156 validation images with pixelwise labels and 154 unlabeled test images. Clip pixel values to $[-300, 200]$.

**Tasks:**

1. Train a ResNet50 for 3-class classification using the training data and no pretrained weights.
2. Plot the training loss together with overall and classwise accuracy on the validation images.
3. Convert pixelwise labels to imagewise labels: assign a class if any pixel in the image belongs to that class; if an image contains both liver and tumor pixels, label it as tumor.

---

## Practical 2 (cont.) — Transfer from DINO-pretrained ResNet50

**Tasks:**

4. Repeat the training using DINO-pretrained ResNet50 weights from `https://github.com/facebookresearch/dino`.
5. The pretrained weights expect 3-channel images. Stack the grayscale CT images channelwise to create pseudo-RGB inputs.
6. Compare the training loss and validation accuracy with the model trained from scratch.
7. What do you observe?

---

## Note — Scope of the exercise

<div class="callout">

The news and CT exercises in the bank also contain uncertainty and explainability parts (Lecture 5 — Visualization and Uncertainty) and a CT segmentation part (Lecture 4 — Architectures, Segmentation and Detection). Those parts are not repeated here. The bank has no separate practical on instruction tuning, in-context learning or vision-language models.

</div>
