---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 5 — Visualization and Uncertainty**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Explanation types:** distinguish local vs global, model-aware vs model-agnostic, and explainable vs interpretable methods.
- **Gradient-based visualization:** explain saliency maps and guided backpropagation; discuss the shattered-gradient problem.
- **Other attribution methods:** explain occlusion analysis, heatmaps, class model visualization, feature visualization and layer-wise relevance propagation.
- **Uncertainty:** explain why softmax outputs are often poorly calibrated and list sources of uncertainty.
- **Bayesian deep learning:** explain the Bayesian neural network objective, variational inference and KL divergence.
- **Approximate inference:** compare Monte Carlo dropout with deep ensembles and explain how disagreement gives uncertainty.

---

## Practical exercises

- Load a pretrained image classifier and produce saliency maps, guided-backprop maps and occlusion heatmaps for selected images.
- Generate class model visualizations for chosen classes with and without smoothing.
- Apply Monte Carlo dropout at test time to obtain predictive uncertainty on a classification or segmentation task.
- Train a small deep ensemble and compare uncertainty and calibration on in-distribution and out-of-distribution inputs.
