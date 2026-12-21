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

**Special Topics**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 12*

---

## Practical 1 — Unimodal image and audio baselines

You have a paired image-and-audio digit dataset with labels:

- 17 560 image/audio training pairs.
- 5 859 image/audio test pairs.
- The image and audio samples are paired but stored in separate data files; take care not to shuffle them inconsistently.

**Tasks:**

1. Design and train a **image-only** digit classifier. Plot training loss and test accuracy, and plot 5 training and 5 test images. Discuss the performance.
2. Design and train an **audio-only** digit classifier. Plot training loss and test accuracy, and plot 5 training and 5 test audio samples. Discuss the performance.
3. Compare and discuss the two unimodal results.

---

## Practical 2 — Multimodal classifier and representations

1. Design and train a multimodal classifier that processes both the image and audio data.
   - Plot training loss and test accuracy.
   - Compare with the unimodal baselines from Practical 1.
2. Repeat the multimodal experiment with a **different fusion strategy** and compare the results.
3. Visualize the representations **before and after the fusion layer** using PCA or t-SNE. Discuss what the visualization shows about the learned multimodal representation.

<div class="callout">

The provided exercise bank does not cover diffusion models, CLIP zero-shot classification or the modality gap.

</div>
