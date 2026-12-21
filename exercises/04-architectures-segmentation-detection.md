---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 4 — Architectures, Segmentation and Detection**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **Classification architectures:** trace the progression from LeNet and AlexNet to VGG, GoogLeNet and ResNet; explain small filters, residual blocks and data augmentation.
- **Transfer learning:** compare pretraining and finetuning for medium datasets with frozen feature extraction for small datasets.
- **Semantic segmentation:** compare patch-based and fully convolutional approaches; explain upsampling, transposed convolution, skip connections, FCN, SegNet and U-Net.
- **Object detection:** explain classification and box-regression heads, sliding windows, region proposals, two-stage vs one-stage detectors, anchors and speed/accuracy trade-offs.
- **Open-vocabulary models:** explain zero-shot classification with CLIP and the idea of open-set detection and segmentation.

---

## Practical exercises

- Train a small image classifier with and without common data augmentations; compare validation accuracy.
- Finetune a pretrained convolutional backbone on a small dataset and compare with a frozen feature extractor.
- Implement a small fully convolutional segmentation network or U-Net; report pixel accuracy and mean IoU and visualize predicted masks.
- Optional: inspect CLIP zero-shot predictions on a small image set.
