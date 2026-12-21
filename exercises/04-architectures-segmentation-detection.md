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

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **LeNet-5:** with no padding, conv stride 1 and pooling stride 2, find the filter dimensions and the input size to the first fully connected layer; compute the number of weights including bias; explain the benefits of convolutions for images and videos. *(HomeExam1/MNIST)*
- **ResNet50:** explain why ResNet50 is a good starting point for 3-class CT image classification without pretrained weights. *(HomeExam2/CTclassification)*
- **FCN segmentation:** explain how fractional strided convolution (deconvolution / transposed convolution) can be used to build a segmentation network and perform upsampling. *(HomeExam2/FCN)*
- **Improving FCN:** describe improvements to the FCN-32s architecture and argue why they will help. *(HomeExam2/FCN2)*

*Not covered by the provided exercises: object detection and open-vocabulary models.*

---

## Practical exercises

- **LeNet-5 in NumPy:** complete the forward and backward passes for ReLU, fully connected, convolutional and max-pooling layers in the mandatory assignment code; run the gradient checks (relative error < 1e-6) and train on the MNIST subset. *(HomeExam1/MNIST, mandatory_assignment)*
- **FCN-32s:** implement FCN-32s with bilinear upsampling on the provided segmentation data and report mean accuracy and mean IoU. *(HomeExam2/FCN / FCN2)*
- **ResNet50 CT classifier:** train the 3-class ResNet50 from scratch on the CT images; plot training loss and overall and classwise validation accuracy. *(HomeExam2/CTclassification)*
