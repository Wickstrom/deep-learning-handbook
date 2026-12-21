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

# Initialization, Dropout, Batch Normalization and Data Augmentation

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 13 · 17 March*

---

## Lecture outline

- Why weight initialization matters
- Xavier/Glorot and He initialization
- Dropout as regularization and approximate inference
- Batch normalization in training and evaluation
- Data augmentation for images
- Combining regularizers in practice

---

## Why weight initialization matters

Deep networks start with randomly initialized weights. Initialization affects whether training can start at all:

- **Symmetry breaking:** if all neurons in a layer have identical weights, they receive identical gradients and never specialize. Random initialization breaks this symmetry.
- **Signal stability:** activations and gradients should not shrink to zero or explode as they pass through many layers.
- If variance changes wildly across layers, gradients vanish or explode and training stalls.
- Initialization interacts with activation choice, layer width, depth and normalization.

A good initialization keeps variance roughly stable in the forward and backward passes while remaining simple and computationally cheap.

---

## Xavier and He initialization

**Xavier/Glorot initialization** (Glorot & Bengio, 2010):

- Designed for sigmoid and tanh activations.
- Balances variance across layers by considering both the number of inputs (fan-in) and outputs (fan-out).
- Keeps activations from collapsing to saturation or growing without bound.

**He initialization** (He et al., 2015):

- Designed for ReLU and other rectifier nonlinearities.
- A ReLU unit zeroes about half of its inputs, reducing variance; He initialization compensates with a larger scale.
- Does not need the same fan-out balancing as Xavier.

Both are usually implemented as normal or uniform distributions with layer-dependent scale. In modern networks, normalization layers reduce sensitivity to initialization, but good initialization still speeds up training and is especially important without batch normalization.

---

## Dropout as regularization

Dropout (Hinton et al., 2012) randomly removes units during training:

- At each training step, each unit is kept or dropped with probability *p*.
- The remaining activations are scaled, or inverted dropout scales during training so evaluation needs no change.
- The network cannot rely on any single neuron and learns redundant representations.
- It prevents co-adaptation: units must be useful in many different subnetworks.

Interpretation: training samples an exponentially large ensemble of subnetworks that share parameters, and evaluation approximates the ensemble. Dropout is therefore a strong regularizer, particularly when labelled data is limited. It is less useful when the model is already underfitting or when the architecture is small.

---

## Dropout and uncertainty

Standard dropout has two modes:

- **Training mode:** stochastic masks, used for regularization.
- **Evaluation mode:** deterministic scaling or inverted dropout, used for prediction.

**Monte Carlo dropout** keeps dropout on at test time:

- Run many forward passes with different random masks for the same input.
- Each pass is a different sampled subnetwork.
- The mean prediction estimates the predictive distribution; the variance or entropy across passes estimates uncertainty.
- This is interpreted as approximate Bayesian inference with a Bernoulli variational posterior.
- It is cheap to add to an existing dropout model, but only captures model uncertainty and depends on a sensible dropout rate and architecture.

---

## Batch normalization

Batch normalization normalizes the activations of a layer across the mini-batch:

- Compute the mean and variance of each feature channel in the current mini-batch.
- Normalize the activations using those statistics.
- Apply a learnable scale and shift, so the layer can restore the identity transformation if that is useful.
- The learnable parameters are trained with backpropagation along with all other weights.

Plain normalization can be too restrictive; the scale and shift restore expressive power. Batch normalization can be applied after fully connected and convolutional layers, usually before the nonlinearity in the original formulation.

---

## Batch normalization: benefits and caveats

Reported benefits:

- More stable training and faster convergence.
- Less sensitivity to weight initialization and learning rate.
- Improved gradient flow through deep networks.
- A mild regularization side effect because mini-batch statistics are noisy.

Training vs evaluation:

- During training, batch statistics are computed from the current mini-batch.
- During evaluation, the layer uses running averages of mean and variance collected during training, or global statistics.
- Forgetting to switch modes, or using tiny batches that give noisy statistics, causes problems.

The original explanation — reducing “internal covariate shift” — has been challenged by Santurkar et al. (2018), who argue the benefit comes more from a smoother optimization landscape. The practical benefits remain widely used.

---

## Data augmentation

Data augmentation expands the training set with label-preserving transformations of the inputs:

- **Geometric:** horizontal flips, small rotations, random crops, translations and scaling.
- **Photometric:** brightness, contrast and colour jitter.
- **Noise and occlusion:** Gaussian noise, cutout, blur and erasing.
- **PCA colour shift:** move slightly along principal colour directions in RGB space.
- **Mixup and cutmix** (more recent): combine images and labels; not a replacement for checking label validity.

For images, augmentation is often one of the most effective ways to improve generalization on small datasets. It encodes useful invariances and reduces overfitting without changing the model. The main rule is that the label must remain valid: rotating a digit can turn a 6 into a 9, and cropping can remove the object or the lesion.

---

## Combining regularizers in practice

There is no single best regularizer; choices interact with data, architecture and optimization:

- Use augmentation when the data is small and label-preserving transformations exist.
- Use batch normalization in deep convolutional and fully connected networks, especially when training is unstable; watch batch size and train/eval behaviour.
- Use dropout in large classifier heads or when a network overfits; tune the rate on validation data.
- Monitor train and validation curves to distinguish underfitting from overfitting.
- Always evaluate regularization changes on a validation split, not on the test set.

A useful diagnostic: if training loss stays high, the model may need more capacity or better optimization; if training loss is low but validation loss rises, add regularization or data.

---

## Summary and next lecture

**Key takeaways**

- Random initialization breaks symmetry; Xavier suits sigmoid/tanh and He suits ReLU-like activations.
- Dropout regularizes by training an implicit ensemble; Monte Carlo dropout turns it into an uncertainty estimator.
- Batch normalization stabilizes optimization using mini-batch statistics, learnable scale/shift and running statistics at evaluation.
- Data augmentation expands the training distribution with label-preserving transformations and is particularly valuable for small image datasets.
- Regularizers should be combined and tuned based on validation behaviour.

**Next:** Lecture 14 — Transfer learning and loss surface.

**Reading:** Glorot & Bengio (2010); He et al. (2015); Ioffe & Szegedy (2015); Srivastava et al. (2014); Santurkar et al. (2018); *Dive into Deep Learning* — [Optimization](https://d2l.ai/chapter_optimization/index.html).
