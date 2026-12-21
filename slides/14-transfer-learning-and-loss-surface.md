---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Transfer Learning and Loss Surface

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 14 · 19 March · under construction*

---

## Lecture outline

- Optimization background
- Transfer learning
- Loss surface
- Generalization

---

## Optimization background

- Learning rate and schedules
- Input shifting and scaling
- Stochastic gradient descent
- Momentum and Nesterov momentum
- Adaptive methods: AdaGrad, RMSprop, Adadelta, Adam
- Second-order methods are usually impractical

---

## Transfer learning

- Reuse representations learned on a large dataset
- Medium dataset: pretrain and finetune the network
- Small dataset: freeze a feature extractor and train a classifier
- Choose how many layers to unfreeze
- Domain shift and domain adaptation
- Self-supervised pretraining as a source of transferable features

---

## Loss surface

- Deep networks are highly non-convex
- Many local minima and saddle points in high dimensions
- Why does gradient descent still work well?
- Visualization of loss landscapes
- Skip connections make landscapes smoother
- Effects of layer width and batch size
- Role of the optimizer and implicit bias

---

## Generalization

- Goal: minimize expected risk, not just training error
- Overfitting and the train/validation gap
- Traditional bounds: hypothesis space, VC dimension, shattering
- Classic bounds fail to explain deep networks
- Tighter validation-based bounds
- Understanding generalization in deep learning remains an active topic
