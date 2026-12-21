---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 12 — Special Topics**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Diffusion models:** explain the forward noising process and the learned reverse denoising process.
- **Diffusion training:** interpret the variational loss terms, noise prediction and common simplifications.
- **Diffusion properties:** explain sampling, strengths and weaknesses, conditional generation and reconstruction applications.
- **Vision-language models:** explain image/text encoders, fusion strategies and where fusion can occur.
- **Large vision-language models:** describe a vision encoder plus projection plus language model architecture.
- **Contrastive learning:** explain CLIP-style contrastive training, NT-Xent loss and zero-shot classification.
- **Modality gap and bias:** explain the cone effect, object bias and information imbalance in contrastive vision-language models.

---

## Practical exercises

- Implement a tiny denoising diffusion model on a 2D toy distribution or MNIST; visualize the noise schedule and generated samples.
- Implement a contrastive/NT-Xent loss from scratch and compare it with a logistic pairwise loss.
- Use a pretrained CLIP-style model for image-text retrieval or zero-shot classification; probe object vs attribute behaviour.
- Optional: run a small diffusion inpainting or reconstruction experiment.
