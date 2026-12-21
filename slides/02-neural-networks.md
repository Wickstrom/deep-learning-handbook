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
  .footer {
    position: absolute;
    left: 54px;
    bottom: 14px;
    max-width: 1040px;
    font-size: 13px;
    color: #64748b;
  }
  .footer a { color: #2563eb; }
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
  .cols.refs {
    grid-template-columns: 1fr 1.1fr;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
  .demo-embed { display: block; }
  .pdf-fallback { display: none; }
  .pdf-fallback img {
    display: block;
    max-height: 380px;
    max-width: 100%;
    margin: 0 auto;
  }
  .small { font-size: 0.82em; }
  @media print {
    .demo-embed { display: none !important; }
    .pdf-fallback { display: block !important; }
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Neural Networks

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

Lecture 2 · December 2026

---

## Neural networks overview

<figure>
<img src="assets/02/overview.svg" alt="A dense neural network with one edge and one neuron highlighted" style="width:100%;height:auto;">
</figure>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a></div>

---

## Supervised learning

<figure>
<img src="assets/02/supervised.svg" alt="Supervised learning loop: data, model, prediction, loss, and parameter update" style="width:96%;height:auto;">
</figure>

$$\min_{\boldsymbol{\theta}} \; \frac{1}{N}\sum_{i=1}^{N}\mathcal{L}\big(f_{\boldsymbol{\theta}}(\mathbf{x}_i), \mathbf{y}_i\big)$$

**Regression:** squared error · **Classification:** softmax + cross-entropy

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_linear-regression/linear-regression.html">§2.1</a>, <a href="https://d2l.ai/chapter_linear-classification/softmax-regression.html">§3.1</a></div>

---

## The artificial neuron

$$z = \mathbf{w}^\top \mathbf{x} + b, \qquad a = \varphi(z)$$

$\mathbf{x}$ input vector · $\mathbf{w}$ weight vector · $b$ bias · $z$ pre-activation · $a = \varphi(z)$ activation

<div class="demo-embed">
<iframe src="demos/neuron/index.html" title="Interactive artificial neuron demo" style="width:100%;height:440px;border:0;border-radius:10px;"></iframe>
</div>

<div class="pdf-fallback">
<img src="assets/02/neuron.svg" alt="2D input plane with the decision boundary z = 0 and activation shading">
<div class="caption">Static fallback: the black line is the decision boundary z = 0; the colour is a = φ(z). The weight vector is normal to the line.</div>
</div>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a></div>

---

## Activation functions: linear and sigmoid

<figure>
<img src="assets/02/activations_a.svg" alt="Linear and sigmoid activation functions with their derivatives" style="width:96%;height:auto;">
</figure>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a></div>

---

## Activation functions: tanh and ReLU

<figure>
<img src="assets/02/activations_b.svg" alt="Tanh and ReLU activation functions with their derivatives" style="width:96%;height:auto;">
</figure>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a></div>

---

## Stacking neurons: one boundary is not enough

<figure>
<img src="assets/02/stacking_fail.svg" alt="OR and AND are separated by one line, while XOR is not linearly separable" style="width:100%;height:auto;">
</figure>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a></div>

---

## Stacking neurons: a hidden layer solves XOR

<div class="demo-embed">
<iframe src="demos/stacking/index.html" title="Interactive stacking-neurons demo for XOR" style="width:100%;height:560px;border:0;border-radius:10px;"></iframe>
</div>

<div class="pdf-fallback">
<img src="assets/02/stacking_solution.svg" alt="Two hidden boundaries create a middle band that separates the XOR classes" style="width:90%;height:auto;">
<div class="caption">Static fallback: two hidden boundaries h₁ = 0 and h₂ = 0 define a new region that one line separates from the rest.</div>
</div>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a></div>

---

## Multi-layer neural network

<figure>
<img src="assets/02/mlp.svg" alt="A two-layer network: input, hidden layer, and output" style="width:94%;height:auto;">
</figure>

$$\mathbf{z}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}, \qquad \mathbf{a}^{(1)} = \varphi\big(\mathbf{z}^{(1)}\big)$$

$$\mathbf{z}^{(2)} = \mathbf{W}^{(2)}\mathbf{a}^{(1)} + \mathbf{b}^{(2)}, \qquad \hat{\mathbf{y}} = \mathrm{softmax}\big(\mathbf{z}^{(2)}\big)$$

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a></div>

---

## Output activation: softmax

<div class="cols">
<div>

**Logits** $\mathbf{z}$: raw class scores (one per class)

$$\hat{y}_k = \frac{\exp(z_k)}{\sum_{j=1}^{K}\exp(z_j)}$$

- $\hat{y}_k \in (0, 1)$ and $\sum_k \hat{y}_k = 1$
- Shift by $\max_j z_j$ for stability

</div>
<div>

<figure>
<img src="assets/02/softmax.svg" alt="Logits 2, 1, minus 1 map to probabilities 0.71, 0.26, 0.04" style="width:100%;height:auto;">
</figure>

</div>
</div>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_linear-classification/softmax-regression.html">§3.1</a>, <a href="https://d2l.ai/chapter_linear-classification/classification.html">§3.4</a></div>

---

## Universal approximation

> **One hidden layer** with a continuous non-polynomial activation can approximate any continuous function on a compact set to any accuracy $\varepsilon > 0$.

- **Says:** wide enough → universal approximator
- **Does not say:** width, how to learn, generalisation
- **Practice:** depth often beats width

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1</a> (Cybenko 1989; Leshno et al. 1993) · See also <a href="https://doi.org/10.1016/0893-6080(91)90009-T">Hornik (1991)</a></div>

---

## Why depth: space folding

<figure>
<img src="assets/02/depth_folding.svg" alt="The tent function composed one to four times: 2, 4, 8, and 16 linear pieces" style="width:100%;height:auto;">
</figure>

$$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - \tfrac12), \qquad z \in [0, 1]$$

> **Each layer doubles the pieces:** 2 ReLU units → $2, 4, 8, \dots, 2^m$ pieces.
>
> **Deep ($m$ layers):** $2m$ hidden units → $2^m$ pieces.
>
> **Shallow (one hidden layer):** $n$ units → at most $n + 1$ pieces; $2^m - 1$ needed ($m = 10$: **20** vs **1,023**).

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/mlp.html">§4.1.3.2</a> (Figure 4.1.6); Telgarsky (2016)</div>

---

## Forward and backward pass

<figure>
<img src="assets/02/forward_backward.svg" alt="Forward pass computes activations left to right; backward pass propagates gradients right to left" style="width:98%;height:auto;">
</figure>

- **Forward:** cache $\mathbf{z}^{(l)}, \mathbf{a}^{(l)}$
- **Backward:** chain rule, reuse the cache
- One sweep gives all $\partial \mathcal{L} / \partial \boldsymbol{\theta}$

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/backprop.html">§4.3</a>, <a href="https://d2l.ai/chapter_mdl-calculus/mdl-chain-rule-graphs.html">§22.3</a></div>

---

## Loss function: classification

<div class="cols">
<div>

True class $c$, one-hot label $\mathbf{y}$, prediction $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{z})$:

$$\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_c = -\sum_{k=1}^{K} y_k \log \hat{y}_k$$

</div>
<div>

- One-hot: $y_k = 1$ for the true class, rest $0$
- Confident and correct: loss → 0
- Confident and wrong: loss → ∞

</div>
</div>

Softmax + cross-entropy: gradient w.r.t. logits is $\hat{\mathbf{y}} - \mathbf{y}$.

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_linear-classification/softmax-regression.html">§3.1</a>, <a href="https://d2l.ai/chapter_linear-classification/classification.html">§3.4</a></div>

---

## Training by gradient descent

<div class="cols">
<div>

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \, \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta})$$

- $\eta$: learning rate
- Mini-batch SGD: gradient from a small batch
- Backpropagation computes $\nabla_{\boldsymbol{\theta}} \mathcal{L}$

</div>
<div>

<figure>
<img src="assets/02/gradient_descent.svg" alt="Gradient descent steps down a convex loss curve" style="width:100%;height:auto;">
</figure>

</div>
</div>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_optimization/gd.html">§9.1</a>, <a href="https://d2l.ai/chapter_optimization/sgd.html">§9.2</a></div>

---

## Backpropagation: computation graph

<figure>
<img src="assets/02/computation_graph.svg" alt="Computation graph for e = (a + b)(b + 1) with forward values and backward gradients" style="width:80%;height:auto;">
</figure>

$$\frac{\partial e}{\partial a} = \frac{\partial e}{\partial c}\frac{\partial c}{\partial a} = d \cdot 1 = 2, \qquad \frac{\partial e}{\partial b} = \frac{\partial e}{\partial c}\frac{\partial c}{\partial b} + \frac{\partial e}{\partial d}\frac{\partial d}{\partial b} = d + c = 5$$

For $e = (a + b)(b + 1)$, $a = 2$, $b = 1$: shared variable → **sum** the contributions.

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/backprop.html">§4.3</a>, <a href="https://d2l.ai/chapter_mdl-calculus/mdl-chain-rule-graphs.html">§22.3</a></div>

---

## Why backprop does not enumerate paths

<figure>
<img src="assets/02/paths.svg" alt="Left: enumerating every path grows exponentially; right: backpropagation visits each node once" style="width:98%;height:auto;">
</figure>

| Paths $2^L$ | $L = 5$: $32$ | $L = 20$: $\approx 10^{6}$ | $L = 50$: $\approx 10^{15}$ |
| --- | ---: | ---: | ---: |

<div class="callout">

**Backprop = dynamic programming:** one backward pass, same cost as the forward pass.

</div>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/backprop.html">§4.3</a></div>

---

## Backpropagation: layer gradients

<figure>
<img src="assets/02/layer_backward.svg" alt="Forward and backward flow through one layer" style="width:98%;height:auto;">
</figure>


<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/backprop.html">§4.3</a></div>

---

## Layers as modules and automatic differentiation

<figure>
<img src="assets/02/modules.svg" alt="Modules connected by a forward contract and a backward contract" style="width:94%;height:auto;">
</figure>

- Module contract: **forward(x)** → output · **backward(grad)** → gradients
- **Autograd:** record the forward pass, run reverse mode

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_builders-guide/model-construction.html">§5.1</a>, <a href="https://d2l.ai/chapter_mdl-calculus/mdl-matrix-calculus-autodiff.html">§22.5</a></div>

---

## Problems with deep networks

**Optimisation:** non-convex · vanishing or exploding gradients

**Generalisation:** overfitting · needs data and regularisation

<figure>
<img src="assets/02/deep_problems.svg" alt="Schematics of vanishing gradients in deep sigmoid networks and of overfitting" style="width:88%;height:auto;">
</figure>

<div class="footer">Source: Dive into Deep Learning, <a href="https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html">§4.4</a>, <a href="https://d2l.ai/chapter_multilayer-perceptrons/generalization-deep.html">§4.5</a></div>

---

## Summary, references and next lecture

<div class="cols refs">
<div>

**Key takeaways**

- Neuron: $z = \mathbf{w}^\top \mathbf{x} + b$, $a = \varphi(z)$
- Depth + nonlinearity → expressive
- Softmax + cross-entropy → classification
- Backprop = reverse-mode autodiff

**Next:** Lecture 3 — Convolutional Neural Networks

</div>
<div>

**Readings:** [Dive into Deep Learning](https://d2l.ai) — §2.1, §3.1, §3.4, §4.1, §4.3, §4.4, §4.5, §5.1, §9.1, §9.2, §22.3, §22.5

**Sources**
- Hornik (1991) — [universal approximation](https://doi.org/10.1016/0893-6080(91)90009-T)
- Telgarsky (2016) — [depth separation](https://proceedings.mlr.press/v49/telgarsky16.html)
- Olah (2015) — [computation graphs](https://colah.github.io/posts/2015-08-Backprop/) (optional)

Assignments follow the course implementation rules.

<small>d2l.ai edition: 2026.12.02 · Course figures and demos</small>

</div>
</div>

<div class="footer">Next: <a href="https://d2l.ai/chapter_convolutional-neural-networks/index.html">Dive into Deep Learning, §6 — Convolutional Neural Networks</a></div>
