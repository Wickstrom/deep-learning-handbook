# FYS-3033 Deep Learning

Slides and exercises for **FYS-3033 Deep Learning** at UiT The Arctic University of Norway.

[Course site](https://wickstrom.github.io/deep-learning-handbook/) · [Textbook](https://d2l.ai)

> **Under development.** Lectures 1–2 are drafted. Lecture 3 exercises are ready; its slides and later lectures are placeholders.

## Course material

### 1. Introduction to deep learning — 22 January

*Under development.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/01/intro/index.html)
[![Understanding exercises](https://img.shields.io/badge/-Understanding%20exercises-green?logo=jupyter&style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/01/intro/exercises-understanding.html)
[![Practical exercises](https://img.shields.io/badge/-Practical%20exercises-green?logo=jupyter&style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/01/intro/exercises-practical.html)
[![Download practical files](https://img.shields.io/badge/-Download%20practical%20files-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/01/intro/exercises-practical-files.zip)

### 2. Neural networks and backpropagation — 22 January

*Under development.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/02/neural-networks/index.html)
[![Understanding exercises](https://img.shields.io/badge/-Understanding%20exercises-green?logo=jupyter&style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/02/neural-networks/exercises-understanding.html)
[![Practical exercises](https://img.shields.io/badge/-Practical%20exercises-green?logo=jupyter&style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/02/neural-networks/exercises-practical.html)
[![Download practical files](https://img.shields.io/badge/-Download%20practical%20files-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/02/neural-networks/exercises-practical-files.zip)
[![Download logistic regression files](https://img.shields.io/badge/-Download%20logistic%20regression%20files-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/02/neural-networks/exercises-practical-logreg-files.zip)

### 3. Convolutional neural networks — 27 January

*Under development.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/03/cnn/index.html)
[![Understanding exercises](https://img.shields.io/badge/-Understanding%20exercises-green?logo=jupyter&style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/03/cnn/exercises-understanding.html)
[![Practical exercises](https://img.shields.io/badge/-Practical%20exercises-green?logo=jupyter&style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/03/cnn/exercises-practical.html)
[![Download practical files](https://img.shields.io/badge/-Download%20practical%20files-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/03/cnn/exercises-practical-files.zip)

### Lectures 4–15

*Under development.*

| Lecture | Date | Slides | Exercises |
|---|---|---|---|
| 4. Architectures, segmentation and detection | 29 January | [Slides](slides/04-architectures-segmentation-detection.md) | [Exercises](exercises/04-architectures-segmentation-detection.md) |
| 5. Visualization and uncertainty | 3 February | [Slides](slides/05-visualization-and-uncertainty.md) | [Exercises](exercises/05-visualization-and-uncertainty.md) |
| 6. Introduction to recurrent neural networks | 5 February | [Slides](slides/06-recurrent-neural-networks-intro.md) | [Exercises](exercises/06-recurrent-neural-networks-intro.md) |
| 7. Recurrent neural networks, gated recurrent units and long short-term memory | 10 February | [Slides](slides/07-recurrent-neural-networks-gated-recurrent-units-long-short-term-memory.md) | [Exercises](exercises/07-recurrent-neural-networks-gated-recurrent-units-long-short-term-memory.md) |
| 8. Attention and application vision | 12 February | [Slides](slides/08-attention-and-application-vision.md) | [Exercises](exercises/08-attention-and-application-vision.md) |
| 9. Autoencoders | 3 March | [Slides](slides/09-autoencoders.md) | [Exercises](exercises/09-autoencoders.md) |
| 10. Variational autoencoders | 5 March | [Slides](slides/10-variational-autoencoders.md) | [Exercises](exercises/10-variational-autoencoders.md) |
| 11. Generative adversarial networks | 10 March | [Slides](slides/11-generative-adversarial-networks.md) | [Exercises](exercises/11-generative-adversarial-networks.md) |
| 12. Special topics | 12 March | [Slides](slides/12-special-topics.md) | [Exercises](exercises/12-special-topics.md) |
| 13. Initialization, dropout, batch normalization and data augmentation | 17 March | [Slides](slides/13-initialization-dropout-batch-normalization-data-augmentation.md) | [Exercises](exercises/13-initialization-dropout-batch-normalization-data-augmentation.md) |
| 14. Transfer learning and loss surface | 19 March | [Slides](slides/14-transfer-learning-and-loss-surface.md) | [Exercises](exercises/14-transfer-learning-and-loss-surface.md) |
| 15. Repetition | Week 15 | [Slides](slides/15-repetition.md) | [Exercises](exercises/15-repetition.md) |

## Build locally

```bash
uv sync
npm ci
./scripts/build_decks.sh
python3 -m http.server --directory build 8000
```

Open <http://localhost:8000>. Sources are in `slides/`, `exercises/`, and `notebooks/`.

GitHub Pages is public. Do not publish private course material.
