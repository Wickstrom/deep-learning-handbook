---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 14 — Transfer Learning and Loss Surface**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Transfer learning strategies:** compare pretraining and finetuning with frozen feature extraction; explain how dataset size and domain shift affect the choice.
- **Practical transfer choices:** discuss which layers to unfreeze, learning-rate choices and self-supervised pretraining as a transfer source.
- **Domain adaptation:** explain the problem when source and target domains differ and describe a basic adaptation approach.
- **Loss surfaces:** explain non-convexity, local minima vs saddle points, and why deep networks train well despite many critical points.
- **Loss landscape factors:** explain the effects of skip connections, layer width, batch size and optimizer on the loss landscape.
- **Generalization:** explain expected risk, overfitting, VC dimension/shattering and why classical generalization bounds fail for deep networks.
- **Optimization recap:** compare SGD, momentum and adaptive optimizers such as Adam, and explain learning-rate schedules.

---

## Practical exercises

- Compare a frozen pretrained feature extractor with full finetuning and partial finetuning on a small image dataset.
- Visualize 1D or 2D loss-landscape slices for networks with and without skip connections or with different widths.
- Run a small domain-adaptation experiment, or compare transfer with training from scratch.
- Optional: implement SGD with momentum and Adam and compare convergence on a small benchmark.
