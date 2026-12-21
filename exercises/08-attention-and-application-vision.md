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

**Attention and Application Vision**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 8*

---

## Understanding — Transformers for text classification

You have a news-classification dataset with 120 000 labeled short news texts in four classes (world, sports, business, technology), plus 7600 unlabeled texts.

Briefly explain why a Transformer model such as BERT could be a good starting point for this task **without pretrained weights**.

You may use a prebuilt Transformer architecture from a library such as Hugging Face, but not pretrained weights.

---

## Practical setup — News classification dataset

- 120 000 labeled short news texts.
- 4 classes: world, sports, business and technology.
- 7600 unlabeled short news texts.
- Create your own validation split from the labeled training data: 80% training and 20% validation.
- Keep the validation split fixed for the experiments below.

---

## Practical 1 — Transformer from scratch

Train a Transformer classifier on the news texts from scratch.

- Do not use pretrained weights, but you may use a prebuilt model implementation.
- Train on the 80% training split and evaluate on the 20% validation split.
- Plot the training loss and validation accuracy curves.
- Discuss your results and how the model behaves during training.

---

## Practical 2 — Pretrained BERT

Fine-tune a pretrained BERT model from Hugging Face on the same news-classification task.

- Use the same training and validation split as in Practical 1.
- Plot the training loss and validation accuracy curves.
- Compare the results with the Transformer trained from scratch in Practical 1.
- What do you observe?

---

## Practical 3 — Layers and computational efficiency

1. Extract representations from the last, second-to-last, third-to-last and fourth-to-last layers of your Transformer model.
2. Apply dimensionality reduction to each representation and plot a 2D visualization. What do you observe?
3. Train a smaller version of the Transformer with fewer layers and compare with the original model:
   - training and validation accuracy;
   - computational efficiency (for example training time or inference speed);
   - the trade-off between model size and performance.

---

## Practical 4 — Uncertainty and unseen examples

1. Briefly describe **one** of the following uncertainty methods:
   - Monte Carlo Dropout
   - Monte Carlo BatchNorm
   - Ensembles
   - Test-Time Augmentation
2. Use the method you described to generate uncertainty estimates for your predictions.
3. Propose a way to use these uncertainty estimates to select predictions that should be reviewed by a human expert.
4. Show examples of inputs flagged for human review and discuss why the model is uncertain about them.
5. Classify the provided unseen examples for the Kaggle submission and explain your solution.

<div class="callout">

The provided exercise bank does not include exercises on self-attention mechanics, positional encoding, vision transformers or multimodal transformers.

</div>
