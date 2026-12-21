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

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **Pretrained weights:** compare results from scratch with pretrained ResNet50 (DINO) on CT classification and with pretrained BERT on news classification; what do you observe? *(HomeExam2/CTclassification, NewsClassification)*
- **Domain adaptation:** explain why the SVHN model performs worse on MNIST; in ADDA, discuss why replacing the discriminator with a mean squared error loss is not a good idea. *(HomeExam2/DomainAdaptation)*
- **Self-supervised transfer:** explain how self-supervised learning can be used in transfer learning; explain SimCLR, SimSiam and DeepCluster and their strengths and weaknesses. *(Repetition/problem1; HomeExamSSL/Practical)*
- **Regularization review:** simplify cross-entropy for a single point, discuss non-stochastic outputs, compute CE in 2N operations, and find the argmin with no regularization and with L1/L2 regularization. *(HomeExam2/Theory3)*

*Not covered by the provided exercises: loss landscapes, local minima, saddle points and VC/generalization bounds.*

---

## Practical exercises

- **CT transfer:** fine-tune pretrained DINO ResNet50 weights on the CT data and compare training loss and validation accuracy with training from scratch. *(HomeExam2/CTclassification)*
- **ADDA domain adaptation:** train the wide LeNet on SVHN and test it directly on MNIST; then train the target feature extractor with an adversarial discriminator (two 500-unit ReLU layers, initialized from the source weights) and compare. *(HomeExam2/DomainAdaptation)*
- **De-shuffling features:** train the VGG-11 BN model to predict quarter permutations; report image-level and quarter-level accuracy; compare k=3 nearest-neighbor classifiers on trained features, raw inputs and random-weight features. *(HomeExam2/Permutation / Permutation2; HomeExamSSL/Practical)*
- **Self-supervised method:** implement one of SimCLR, SimSiam or DeepCluster with the same encoder; train on de-shuffled images and repeat the nearest-neighbor comparison. *(HomeExamSSL/Practical)*
