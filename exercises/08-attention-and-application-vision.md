---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 8 — Attention and Application Vision**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **Transformer for text classification:** explain why a Transformer model such as BERT could be a good starting point for the news classification task without pretrained weights. *(HomeExam2/NewsClassification)*

*Not covered by the provided exercises: self-attention mechanics, positional encoding, vision transformers and multimodal transformers.*

---

## Practical exercises

- **Transformer from scratch:** train the Transformer model on the news texts (4 classes, 80/20 split); plot training loss and validation accuracy and discuss. *(HomeExam2/NewsClassification)*
- **Pretrained BERT:** fine-tune the pretrained BERT weights from Huggingface and compare with training from scratch. *(HomeExam2/NewsClassification)*
- **Layers and efficiency:** extract representations from the last, second-to-last, third-to-last and fourth-to-last layers and plot 2D visualizations; train a model with fewer layers and compare accuracy and efficiency. *(HomeExam2/NewsClassification)*
- **Uncertainty and unseen data:** use one of MC Dropout, MC BatchNorm, Ensembles or Test-Time Augmentation to flag uncertain predictions; classify the unseen examples for the Kaggle submission and explain your solution. *(HomeExam2/NewsClassification)*
