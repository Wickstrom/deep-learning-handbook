---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 10 — Variational Autoencoders**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **VAE loss:** interpret each term of the VAE loss; explain why the last term is intractable and what the objective means if that term is removed. *(exercises/vae/variationalAE.tex)*
- **Reparameterization trick:** explain its purpose in VAEs and show that the reparameterized sample follows the intended normal distribution. *(vae/reparameterizationTrick.tex; HomeExam2/Theory)*
- **Gaussian KL:** derive the KL divergence between two univariate Gaussians and discuss how the result is used in VAEs. *(HomeExam2/Theory / Theory4)*
- **Bernoulli KL:** derive the KL divergence between two Bernoulli distributions and discuss how it is used in VAEs. *(HomeExam2/Theory2 / Theory5)*

---

## Practical exercises

- **MNIST VAE:** train the encoder 784-500-500-128 and decoder 128-500-500-784 on MNIST; generate handwritten digits; interpolate linearly in latent space between a 3 and an 8 and between other digit pairs. *(exercises/vae/VAEimplementation.tex)*
- **Exponential latent space:** implement a VAE that uses the exponential distribution in the latent space with the inverse-CDF reparameterization x = -(1/lambda) ln(a), a ~ Uniform(0,1). *(exercises/gans/exponential_gan_draft.tex)*

*Not covered by the provided exercises: conditional VAEs and beta-VAE.*
