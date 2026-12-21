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

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **NT-Xent:** show the decomposition of NT-Xent for a positive pair and show its gradient with respect to u. *(HomeExamSSL/Theory; HomeExamMML/Theory)*
- **NT-Xent vs NT-Logistic:** show the gradient of the logistic pairwise loss and compare with NT-Xent, focusing on how negative samples are weighted. *(HomeExamSSL/Theory; HomeExamMML/Theory)*
- **Temperature:** discuss the role of tau in both loss functions and what happens when it is very small or very large. *(HomeExamSSL/Theory; HomeExamMML/Theory)*
- **Multimodal fusion:** explain how multimodal learning combines multiple sources and describe at least two fusion strategies. *(HomeExamMML/practical)*

*Not covered by the provided exercises: diffusion models, CLIP zero-shot classification and the modality gap.*

---

## Practical exercises

- **Unimodal baselines:** train separate image and audio classifiers on the paired digits dataset; plot loss/test accuracy and five training and test examples; compare the two modalities. *(HomeExamMML/practical)*
- **Multimodal classifier:** design and train an image+audio classifier; compare with the unimodal results; repeat with a different fusion strategy. *(HomeExamMML/practical)*
- **Representation visualization:** visualize representations before and after the fusion layer with PCA or t-SNE and discuss. *(HomeExamMML/practical)*
