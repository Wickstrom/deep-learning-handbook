---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Architectures, Segmentation and Detection

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 4 · 29 January · under construction*

---

## Lecture outline

- Classification architectures
- Semantic segmentation
- Object detection
- Open-vocabulary models

---

## Classification architectures

- LeNet and AlexNet: early convolutional classifiers
- VGG: deep stacks of small filters
- GoogLeNet: multi-branch inception blocks
- ResNet: skip connections for very deep networks
- Data augmentation: flips, crops, jitter, noise, colour shifts
- Generalizing to smaller datasets: pretrain and finetune, or extract features

---

## Semantic segmentation

- Pixel-wise classification; end-to-end learnable segmentation networks
- Patch-based segmentation: simple but expensive
- Fully convolutional networks: replace dense layers with convolutions
- Upsampling: bilinear, transposed convolution, encoder-decoder
- Skip connections preserve fine spatial detail
- Examples: FCN, SegNet, U-Net

---

## Object detection

- Single object: classification head plus box regression head
- Multiple objects: sliding windows and region proposals
- Two-stage detectors: R-CNN, Fast R-CNN, Faster R-CNN
- One-stage detectors: YOLO, SSD, anchor boxes
- Trade-offs between speed and accuracy

---

## Open-vocabulary models

- CLIP-style zero-shot classification
- Open-set object detection
- Open-vocabulary segmentation
- From fixed label sets to text-conditioned predictions
