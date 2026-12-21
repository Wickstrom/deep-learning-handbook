---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Visualization and Uncertainty

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 5 · 3 February · under construction*

---

## Lecture outline

- Visualization and understanding
- Local and global explanations
- Uncertainty in deep learning

---

## Visualizing predictions

- Local versus global explanations
- Model-aware versus model-agnostic methods
- Saliency maps from gradients
- Guided backpropagation
- Occlusion and heatmap methods
- Layer-wise relevance propagation (LRP)

---

## Visualizing the model

- Class model visualization: optimize an input to maximize a class score
- Feature visualization: optimize inputs for neurons or filters
- Shattered gradients in deep networks
- Limitations: explanations are approximate and can be misleading

---

## Uncertainty in deep learning

- Softmax scores are often poorly calibrated
- Sources of uncertainty: data, model, distribution shift
- Bayesian neural networks: distribution over weights
- Approximate inference with variational methods
- Monte Carlo dropout at test time
- Deep ensembles and disagreement between models
