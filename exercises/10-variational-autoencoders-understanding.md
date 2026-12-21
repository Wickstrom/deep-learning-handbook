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

# Understanding exercises

**Variational Autoencoders**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 10*

---

## Problem 1 — The VAE loss

**Given:** the VAE loss for a sample $x^{(i)}$:

$$\begin{aligned}
\log p_\theta(x^{(i)}) = \;& \mathbb{E}_z\!\left[\log p_\theta(x^{(i)}\mid z)\right]
- \mathbb{E}_z\!\left[\log \frac{q_\phi(z\mid x^{(i)})}{p_\theta(z)}\right] \\
& + \mathbb{E}_z\!\left[\log \frac{q_\phi(z\mid x^{(i)})}{p_\theta(z\mid x^{(i)})}\right],
\end{aligned}$$

where $x^{(i)}$ is an input sample and $z$ is a latent variable describing the sample $x^{(i)}$.

**Task:**

1. What is the interpretation of each term?
2. Why is the last term intractable?
3. What is the interpretation of the objective if the last term is removed?

---

## Problem 2 — The reparameterization trick

**Given:** the latent variable $z$ is sampled from a normal distribution with parameters $\mu_{z\mid x}$ and $\sigma_{z\mid x}$ that are learned by the encoder of a VAE. The reparameterization trick samples

$$z = \mu_{z\mid x} + \sigma_{z\mid x}\epsilon, \qquad \epsilon \sim \mathcal{N}(0,1).$$

**Task:**

1. What is the purpose of the reparameterization trick in VAEs?
2. Show that $z$ follows a normal distribution with parameters $\mu_{z\mid x}$ and $\sigma_{z\mid x}$.

---

## Problem 3 — The reparameterization trick for a Bernoulli VAE

**Given:** some generative models use a latent variable to describe the data and generate new samples. In a Bernoulli VAE, the latent variable is binary and sampled from a Bernoulli distribution with parameter $p_{z\mid x}$, which is predicted by the encoder. Because this distribution is discrete, the reparameterization trick uses a continuous relaxation with uniform noise:

$$z = \operatorname{sigmoid}\!\left(\frac{\log\frac{p_{z\mid x}}{1-p_{z\mid x}} + \log\frac{u}{1-u}}{\tau}\right), \qquad u \sim \mathrm{Uniform}(0,1),$$

where $\tau > 0$ is a temperature and $\operatorname{sigmoid}(a) = 1/(1+e^{-a})$.

**Task:**

1. Show that in the limit $\tau \to 0$, $z$ follows a Bernoulli distribution with parameter $p_{z\mid x}$.
2. Explain why the exact Bernoulli sample cannot be used for backpropagation and what role the temperature $\tau$ plays during training.
