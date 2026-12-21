---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
style: |
  section {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 25px;
    line-height: 1.36;
    color: #0f172a;
    padding: 34px 54px 44px;
  }
  section h1 {
    font-size: 54px;
    color: #0f172a;
    margin-bottom: 12px;
  }
  section h2 {
    font-size: 38px;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 12px 0;
    padding-bottom: 6px;
    border-bottom: 3px solid #2563eb;
    display: inline-block;
  }
  section p {
    margin: 0.32em 0;
  }
  section ul, section ol {
    margin: 0.3em 0 0.3em 1.05em;
  }
  section li {
    margin: 0.24em 0;
  }
  section strong {
    color: #0f172a;
  }
  section a {
    color: #2563eb;
    text-decoration: none;
  }
  section code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.88em;
  }
  section pre {
    font-size: 0.74em;
    line-height: 1.3;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 14px;
  }
  section pre code {
    font-size: 1em;
  }
  section .katex-display {
    font-size: 1.12em;
    margin: 0.5em 0;
  }
  section blockquote {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 12px 18px;
    margin: 0.5em 0;
    border-radius: 0 8px 8px 0;
    font-size: 1.02em;
  }
  section table {
    margin: 0.45em auto;
    border-collapse: collapse;
    font-size: 1.05em;
  }
  section th, section td {
    padding: 4px 20px;
  }
  section::after {
    color: #94a3b8;
    font-size: 14px;
  }
  figure { margin: 0; text-align: center; }
  figure img { max-width: 100%; height: auto; }
  .caption {
    font-size: 17px;
    color: #64748b;
    margin-top: 6px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 34px;
    align-items: center;
  }
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
  .callout.warn {
    border-left-color: #d97706;
    background: #fffbeb;
  }
  .callout.good {
    border-left-color: #059669;
    background: #ecfdf5;
  }
  .callout.bad {
    border-left-color: #dc2626;
    background: #fef2f2;
  }
  .callout.muted {
    border-left-color: #6b7280;
    background: #f9fafb;
  }
  section.compact {
    font-size: 21px;
  }
  section.compact h2 {
    font-size: 33px;
  }
  section.compact table {
    font-size: 0.98em;
  }
  section.compact li {
    margin: 0.14em 0;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Architectures, Segmentation and Detection

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 4 · 29 January*

---

## Lecture outline

- Classification architectures: LeNet, AlexNet, VGG, GoogLeNet and ResNet
- Data augmentation and transfer to smaller datasets
- Semantic segmentation and fully convolutional networks
- Object detection: single objects, multiple objects and architectures
- Open-vocabulary and text-conditioned vision models

---

## Learning architectures

Since 2012, progress on ImageNet has come from a small number of reusable design ideas:

| Model | Year | Main idea |
|---|---|---|
| LeNet | 1998 | Convolution and pooling for handwritten digit recognition |
| AlexNet | 2012 | ReLU, dropout, data augmentation and GPU training |
| VGG | 2014 | Deep stacks of small 3×3 filters |
| GoogLeNet | 2014 | Efficient multi-branch inception blocks |
| ResNet | 2015 | Residual skip connections for very deep networks |

The architectures differ, but all build on the same convolutional building blocks from Lecture 3.

---

## What each architecture contributed

- **LeNet:** showed that learned convolutional features can replace hand-crafted features for document recognition.
- **AlexNet:** made deep convolutional networks practical with ReLU, dropout, data augmentation and fast GPU implementation.
- **VGG:** showed that depth built from small filters is a simple, strong recipe. Stacking two 3×3 filters sees a larger area with fewer parameters than a single larger filter.
- **GoogLeNet:** used parallel branches with different filter sizes, making better use of parameters and compute.
- **ResNet:** introduced skip connections that let information bypass layers. This made networks with tens or hundreds of layers trainable and became a standard backbone for many vision tasks.

<div class="callout">

Architecture design is a trade-off between accuracy, parameter count, memory, latency and the amount of available data. A larger model is not automatically better.

</div>

---

## Data augmentation

Data augmentation generates additional training examples by applying label-preserving transformations.

Common image augmentations:

- horizontal flips and small rotations;
- random crops and translations;
- brightness, contrast, colour and noise jitter;
- moving slightly along a principal colour component in RGB space.

Augmentation expands the effective dataset and encodes useful invariances. It is especially valuable when labelled data is limited, but every transformation must be checked: a crop that removes the object, or a rotation that changes the label in digit recognition, is not label-preserving.

---

## Reusing pretrained networks

A network trained on a large dataset such as ImageNet learns general visual features that transfer to other tasks.

- **Medium-sized dataset:** initialize from pretrained weights and fine-tune the whole network on the new task.
- **Small dataset:** freeze the pretrained network as a feature extractor and train a new classifier on top.
- **Intermediate cases:** fine-tune only later layers, or use a smaller learning rate for pretrained layers.

This is transfer learning: the large dataset supplies useful representations, and the small target dataset only has to adapt them. It is the practical link between classification research and real-world problems with limited labels.

---

## Semantic segmentation

Semantic segmentation assigns a class label to every pixel, producing a dense prediction with the same spatial layout as the input image.

- Traditional pipelines used hand-crafted features and independent pixel or region classifiers.
- End-to-end convolutional segmentation networks learn features and pixel labels jointly.
- Dense predictions are more informative than a single image-level label: they say *where* the classes appear.

Why is it harder than classification?

- The output is high-dimensional and must preserve spatial detail.
- Class imbalance is common: background pixels often dominate.
- The network must combine local texture with global context.

---

## From patches to fully convolutional networks

Two broad approaches:

**Patch-based segmentation**

- Crop a patch around each pixel and classify the patch.
- Intuitive, but extremely expensive because many overlapping patches repeat work.
- Limited context and no direct end-to-end training of the whole image.

**Fully convolutional networks (FCNs)**

- Replace the dense classification layers of a CNN with convolutional layers.
- Apply the network once to the whole image and produce a spatial prediction map.
- Efficient, not tied to one fixed input size, end-to-end trainable and usually more accurate.

FCNs need a way to map low-resolution feature maps back to pixel resolution.

---

## Upsampling and skip connections

To produce a full-resolution segmentation map, the network must upsample its coarse features:

- **Bilinear upsampling:** fixed interpolation, no learned parameters.
- **Transposed convolution:** also called fractional strided convolution or deconvolution. It learns how to spread a coarse feature map into a larger one.
- **Encoder-decoder:** downsampling extracts context, and an upsampling decoder restores spatial detail.

Skip connections are important:

- Deep downsampling loses fine boundaries and small objects.
- Skip connections pass high-resolution features from early encoder layers to the decoder.
- **SegNet** reuses pooling indices during upsampling; **U-Net** concatenates encoder features with decoder features.

<div class="callout good">

Coarse features carry *what* is present; fine features carry *where* it is. Skip connections combine both.

</div>

---

## Object detection: a single object

For an image containing one object, a network can share a backbone and use two heads:

- a **classification head** that predicts the object class;
- a **box regression head** that predicts the coordinates of a bounding box, such as centre position, width and height.

The two losses are combined and trained jointly: one loss rewards correct classification and the other rewards tight box localization. A classifier alone only answers *what*; detection also answers *where*.

---

## Object detection: multiple objects

For several objects, the network must find an unknown number of boxes and classes:

- **Sliding windows:** run a classifier at many positions and scales. Simple, but expensive.
- **Region proposals:** first propose candidate regions, then classify and refine them.
- **Two-stage detectors:** R-CNN, Fast R-CNN and Faster R-CNN. Faster R-CNN learns a region proposal network and shares features with the detection head.
- **One-stage detectors:** YOLO and SSD predict boxes and classes directly over a grid of anchors. They are faster but historically less accurate on small objects.

YOLO-style grid output encodes several boxes and class scores per grid cell. The speed–accuracy trade-off depends on the application: real-time detection cares about latency, while offline analysis can afford a slower, more accurate model.

---

## Open-vocabulary models

Traditional detectors and segmenters are limited to a fixed label set chosen at training time. Open-vocabulary models replace fixed classes with language:

- **CLIP-style zero-shot classification:** compare an image representation with text prompts for candidate classes; predict the best matching prompt without task-specific training.
- **Open-set object detection:** detect objects beyond a closed set of known classes, including unknown or novel objects.
- **Open-vocabulary segmentation:** segment regions described by arbitrary text, including parts and attributes.

The common shift is from fixed class indices to **text-conditioned predictions**. This makes models more flexible, but introduces new challenges: prompt design, text–image alignment, bias and evaluation on rare concepts.

---

## Summary and next lecture

**Key takeaways**

- Convolutional architectures progressed from LeNet to AlexNet, VGG, GoogLeNet and ResNet through better use of depth, small filters, branches and skip connections.
- Data augmentation and pretrained representations are essential when labelled data is limited.
- Segmentation is pixel-wise classification; FCNs replace dense layers with convolutions and use upsampling and skip connections to recover spatial detail.
- Detection combines classification with box regression, using two-stage or one-stage designs.
- Open-vocabulary models connect vision to language and remove the fixed-label assumption.

**Next:** Lecture 5 — Visualization and uncertainty.

**Reading:** *Dive into Deep Learning* — [Modern Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-modern/index.html), [Computer Vision](https://d2l.ai/chapter_computer-vision/index.html).
