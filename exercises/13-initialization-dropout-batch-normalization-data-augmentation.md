---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 13 — Initialization, Dropout, Batch Normalization and Data Augmentation**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **Initialization:** describe the importance of random initialization; derive He initialization, stating and discussing its assumptions; discuss how He differs from Xavier initialization. *(HomeExam2/Theory2 / Theory4)*
- **Dropout:** explain Dropout and the role of Dropout in Bayesian deep learning. *(HomeExam2/FCN, outlierdetection; Repetition/problem1)*
- **Batch normalization:** explain Batch Normalization and why VGG-11 with BN after the convolutional layers is a good starting point for the 96x96 image classification task. *(HomeExam2/FCN, outlierdetection)*

*No provided exercise covers data augmentation.*

---

## Practical exercises

- **VGG-11 with BN:** train VGG-11 with BN after the convolutional layers from scratch (no pretrained weights or premade Torchvision model) on the planes/ships/trucks data. *(HomeExam2/outlierdetection)*
- **Dropout in VGG-11:** include Dropout with rate 0.5 after the two 4096-filter layers and discuss the results. *(HomeExam2/outlierdetection)*
- **Dropout in FCN-32s:** include Dropout with rate 0.5 after the two 4096-filter layers of the FCN and discuss the results. *(HomeExam2/FCN)*
