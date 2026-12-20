---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Convolutional Neural Networks

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 3 — under construction*

---

## Why convolutions?

*Slides in preparation.*

<!--
Planned topics: local receptive fields, weight sharing, translation
equivariance, parameter count versus a fully connected layer.
-->

---

## Convolutional neural network architectures

*Slides in preparation.*

<!--
Planned topics: convolution, pooling, stride and padding, classic convolutional
network architectures, and modern convolutional blocks.
-->

---

## The convolution operation

<div style="font-size:0.85em;color:#475569;margin-bottom:6px;">
Use the sliders to move the 3×3 vertical edge detector. The receptive field in
the input is highlighted in blue and the corresponding output cell in amber;
only the output for the current position is shown.
</div>

<iframe src="demos/convolution/index.html" title="Interactive convolution demo" style="width:100%;height:435px;border:0;border-radius:10px;"></iframe>

---

## Stride, padding and filter size

<div style="font-size:0.85em;color:#475569;margin-bottom:6px;">
Change the filter size <em>k</em>, padding <em>p</em> and stride <em>s</em> to see
how the output size changes. Padding adds a border of zeros and stride controls
how far the filter moves between output positions.
</div>

<iframe src="demos/stride_padding/index.html" title="Interactive stride, padding and filter-size demo" style="width:100%;height:450px;border:0;border-radius:10px;"></iframe>
