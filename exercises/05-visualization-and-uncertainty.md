---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 5 — Visualization and Uncertainty**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **Local vs global:** explain one approach to interpret a specific prediction and one approach to interpret the model as a whole. *(HomeExam2/explainability)*
- **XAI methods:** briefly describe the purpose of XAI and one of Saliency, GRAD-CAM, SmoothGrad or LIME. *(HomeExam2/CTclassification)*
- **Backpropagation visualization:** explain how backpropagation can be used to visualize and understand predictions, and how guided backpropagation alters backpropagation. *(Repetition/problem1)*
- **Dropout and uncertainty:** explain Dropout, how it models uncertainty via Monte Carlo Dropout, and its role in Bayesian deep learning. *(HomeExam2/explainability; Repetition/problem1)*
- **Uncertainty methods:** briefly describe one of Monte Carlo Dropout, Monte Carlo BatchNorm, Ensembles or Test-Time Augmentation. *(HomeExam2/NewsClassification)*
- **Entropy:** explain why the entropy of the mean softmax output can be interpreted as uncertainty. *(HomeExam2/outlierdetection)*

---

## Practical exercises (1/2) — visualization

- **VGG16 explanations:** implement VGG16 with ImageNet weights and report validation accuracy; report top-5 predictions, class saliency maps and guided backpropagation maps for 5 test images. *(HomeExam2/explainability)*
- **Class model visualization:** produce class model visualizations for 3 random classes with and without Gaussian smoothing every 5 steps; discuss. *(HomeExam2/explainability)*
- **Traffic signs and backdoors:** train ResNet-18 on the traffic sign data (80/20 stratified split); use saliency maps and 10x10 occlusion analysis for the failing class; propose and test a training-data modification to remove the backdoor. *(HomeExam2/trafficsignExp)*
- **CT explanations to segmentation:** implement your chosen XAI method; explain tumor predictions for 5 validation images; turn explanations into binary liver/tumor predictions and compute IoU against the labels. *(HomeExam2/CTclassification)*

---

## Practical exercises (2/2) — uncertainty

- **MC dropout on test images:** compute predictive uncertainty for the 5 test images from the VGG16 exercise using Dropout; discuss. *(HomeExam2/explainability)*
- **Outlier detection with MC dropout:** use 10 stochastic forward passes with dropout, mean softmax and entropy; plot histograms for known vs unwanted class and choose a threshold; report unwanted images detected and wanted images removed. *(HomeExam2/outlierdetection)*
- **Uncertainty on text:** use one of MC Dropout, MC BatchNorm, Ensembles or Test-Time Augmentation to generate uncertainty estimates for the news classifier and propose how to flag predictions for human review. *(HomeExam2/NewsClassification)*
