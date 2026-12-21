---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 11 — Generative Adversarial Networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **GAN objective:** describe each term of the minimax value function and explain how alternating updates of D and G achieve the goal; sketch how the discriminator and generator cost curves should look if the generator succeeds. *(exercises/gans/cost_func.tex)*
- **Optimal discriminator:** show that D(x) = 1/2 when p_g = p_data and that the optimum corresponds to -log(4). *(HomeExam2/Theory, Theory2, Theory5)*

*Not covered by the provided exercises: WGAN, DCGAN, progressive growing, mode collapse and GAN evaluation.*

---

## Practical exercises

- **Bivariate normal GAN:** implement a GAN that generates samples from a bivariate normal with mean [5.1, 1.7] and covariance [[2, 0.3], [0.3, 1.2]]. *(exercises/gans/implementation.tex)*
- **MNIST GAN:** train the discriminator 784-500-500-1 and generator 128-500-500-784 on MNIST; plot generator and discriminator losses, compare with the cost-function discussion and generate digits. *(exercises/gans/MNIST_gan.tex)*
