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

# Visualization and Uncertainty

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 5 · 3 February*

---

## Lecture outline

- Why we need to understand model decisions
- Local and global explanations
- Saliency, guided backpropagation, occlusion and relevance methods
- Class model and feature visualization
- Uncertainty in deep learning
- Bayesian approximations, Monte Carlo dropout and ensembles

---

## Why understanding matters

Deep networks are used in safety-critical settings such as medical diagnosis, autonomous driving and industrial inspection. In these settings, a prediction is not enough:

- Users need to know **why** a model made a decision.
- Engineers need to **debug** failures and detect shortcuts.
- Regulators and domain experts need **evidence** that the model relies on relevant information.
- A model that is right for the wrong reason can fail badly under distribution shift.

Visualization and uncertainty estimation are two complementary ways to open the black box: one asks *what the model is looking at*, the other asks *how confident the model is*.

---

## A taxonomy of explanations

Explanations differ along three axes:

| Axis | Options | Question answered |
|---|---|---|
| Scope | Local vs global | Explain one prediction vs the whole model |
| Access | Model-aware vs model-agnostic | Use internals vs only inputs and outputs |
| Timing | Inherent vs post-hoc | Interpretable by design vs explained afterwards |

Inherently interpretable models include linear models and decision trees. The **Occam dilemma** (Breiman, 2001) notes that simple interpretable models may be less accurate, while accurate flexible models are harder to interpret. Post-hoc methods try to get both, but their explanations are approximations and must be interpreted carefully.

---

## Saliency maps

A saliency map estimates which input pixels matter most for a particular prediction.

- Compute how the score of the predicted class changes with respect to each input pixel.
- For a neural network, this can be obtained with a single backward pass.
- Bright regions indicate pixels to which the prediction is sensitive.

Limitations:

- Gradients are local and noisy; sensitivity is not the same as causation.
- Saliency often highlights edges and texture rather than whole objects.
- Different methods can disagree on the same image.

Still, saliency is a fast and useful first diagnostic, especially when compared across images and models.

---

## Guided backpropagation

Guided backpropagation modifies the backward pass through ReLU units:

- In the forward pass, negative pre-activations are set to zero as usual.
- In the backward pass, negative gradients are also set to zero before they are propagated further.
- Only positive evidence flowing forward and positive relevance flowing backward survives.

Compared with plain saliency, guided backpropagation often produces sharper, more object-like visualizations. It is still a gradient-based approximation, not a faithful causal explanation: the visualization depends on the chosen ReLU modification and can miss features that inhibit the prediction.

---

## Occlusion, heatmaps and relevance propagation

A family of perturbation and attribution methods complements gradient saliency:

- **Occlusion analysis:** cover part of the input with a patch and measure how the prediction changes. Important regions cause a large drop in the target score.
- **Extremal perturbations / smooth masks:** learn a mask that removes the smallest region causing a large prediction change; smoothness regularizes the mask.
- **Layer-wise relevance propagation (LRP):** start from the output score and redistribute relevance backward through the network according to local propagation rules, producing a pixel-wise heatmap.

Occlusion is model-agnostic and intuitive but expensive. LRP is model-aware and fast, but the redistribution rules are heuristic and must be validated against the model's behaviour.

---

## Visualizing the model: class and feature visualization

Instead of explaining one prediction, global visualization asks what the model has learned in general.

- **Class model visualization:** start from noise or an image and optimize the input to maximize the unnormalized score of a chosen class.
- **Feature visualization:** optimize an input to maximally activate a particular neuron, filter or layer, or a combination of neurons.
- Both use gradient ascent in input space rather than updating model weights.
- Regularization keeps the optimized image interpretable: blurring with a Gaussian kernel every few steps, transforming, or penalizing high frequencies.

These images reveal reusable motifs and global biases, but they are not photographs of what the training data looks like. Optimization can exploit artifacts, and **shattered gradients** make gradient-based visualizations increasingly noisy in very deep networks.

---

## Uncertainty in deep learning

Softmax outputs are often treated as probabilities, but they are frequently poorly calibrated:

- A model can be highly confident and wrong.
- Small adversarial perturbations can change a confident prediction.
- Accuracy on the training distribution does not guarantee reliable confidence under shift.

Sources of uncertainty include:

- **Data uncertainty:** noise, blur, occlusion or ambiguity in the input.
- **Model uncertainty:** limited data and uncertainty about parameters.
- **Distribution shift:** inputs unlike anything seen during training.

The goal is a model that can say *“I do not know”* rather than always producing a confident answer.

---

## Bayesian neural networks

A Bayesian neural network puts a distribution over the weights rather than a single point estimate:

- Instead of one deterministic function, the model represents many plausible functions.
- The predictive distribution averages over these functions, and its spread measures uncertainty.
- The exact posterior over weights is intractable for deep networks.
- **Variational inference** replaces the intractable posterior with a simpler tractable distribution and minimizes the KL divergence between them.
- Optimization balances fitting the data with staying close to the prior.

Bayesian deep learning is conceptually clean but computationally difficult; practical methods use approximations such as dropout, ensembles or Laplace approximations.

---

## Monte Carlo dropout

Dropout can be interpreted as a variational Bernoulli approximation to a Bayesian neural network.

- During training, dropout samples a different subnetwork at each step.
- For **Monte Carlo dropout**, keep dropout active at test time and run several forward passes for the same input.
- Each pass corresponds to a different sampled subnetwork.
- The mean of the predictions is the predictive estimate; the variance, entropy or disagreement across passes is the predictive uncertainty.
- More forward passes give a better Monte Carlo estimate but cost more compute.

This is simple to implement on top of a dropout-trained network, but it is an approximation and can underestimate uncertainty when the architecture or dropout rate is poorly chosen.

---

## Other uncertainty methods

- **Monte Carlo BatchNorm:** keep batch-normalization layers in stochastic training mode at test time and sample predictions across passes.
- **Deep ensembles:** train several models with different initializations or data orders and measure disagreement. Simple and effective, but training cost scales with ensemble size.
- **Test-time augmentation:** apply several label-preserving transformations to a test input, predict on each, and aggregate the predictions. Disagreement across augmented views indicates uncertainty.
- **Calibration methods:** post-process confidence scores so predicted probabilities match observed frequencies.

Uncertainty estimates are useful for triage: flag uncertain predictions for human review, abstain when the model is unreliable, or route cases to a more expensive method.

---

## Summary and next lecture

**Key takeaways**

- Explanations can be local or global, model-aware or model-agnostic, inherent or post-hoc.
- Saliency and guided backpropagation use gradients; occlusion perturbs inputs; LRP redistributes relevance; class and feature visualization optimize inputs to reveal what the model has learned.
- Explanations are approximate and can be misleading; combine methods and validate against domain knowledge.
- Softmax confidence is not reliable uncertainty.
- Bayesian approximations, Monte Carlo dropout, ensembles and test-time augmentation provide practical uncertainty estimates.

**Next:** Lecture 6 — Introduction to recurrent neural networks.

**Reading:** *Dive into Deep Learning* — [Optimization](https://d2l.ai/chapter_optimization/index.html) for the training background; papers by Simonyan et al. (2013), Springenberg et al. (2015), Gal & Ghahramani (2016) and Lakshminarayanan et al. (2017).
