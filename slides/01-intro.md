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

# Deep Learning

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 1 · Introduction*

---

## Deep learning is everywhere

<div class="cols">
<div>

- **Computer vision** — recognising, locating and segmenting objects.
- **Language and speech** — transcription, translation, assistants.
- **Reinforcement learning** — games, robotics and control.
- **Science and medicine** — imaging, proteins, weather, materials.

The same recipe shows up again and again:

> a flexible model with many parameters,
> trained on data by gradient descent,
> on fast parallel hardware.

The results are often surprising: one architecture family can caption an
image, translate a sentence and beat a world champion at Go.

</div>
<div>

<figure>
<img src="assets/01/dl_everywhere.png" alt="Image captioning example with a vision network and a language model">
<div class="caption">Image captioning: a vision network encodes the image and a language model writes a description.</div>
</figure>

</div>
</div>

---

## Computer vision

<div class="cols">
<div>

- **Classification** — *what is in this image?*
- **Object detection** — *what is where?* Bounding boxes and labels.
- **Semantic / instance segmentation** — a class for every pixel.
- **Video** — tracking, action recognition, summarisation.
- **Captioning** — images to sentences.
- **Generation** — super-resolution, editing, deepfakes.

A single autonomous-driving frame exercises most of the list at once:
lane markings, cars, pedestrians, signs and cyclists, all under real-time
constraints.

</div>
<div>

<figure>
<img src="assets/01/self_driving.png" alt="Detections overlaid on an autonomous-driving scene">
<div class="caption">Detections overlaid on a driving scene (course slides).</div>
</figure>

</div>
</div>

---

## Language and speech

<div class="cols">
<div>

- **Speech recognition** — audio to text, now the default on phones.
- **Machine translation** — one sequence into another.
- **Conversational models** — dialogue, summarisation, code.
- **Large language models** — one model, many tasks, prompted in natural
  language.

The gains were not subtle. On a standard speech-recognition benchmark
(Dahl et al., 2012):

| System | RT03S | FSH |
|---|---:|---:|
| Hand-crafted features | 27.4 % | 23.6 % |
| Deep neural network | 18.5 % | 16.1 % |

Word error rate, lower is better. A roughly one-third relative reduction
from swapping the front end for a learned one.

</div>
<div>

### Why sequence models matter

- Speech and text are **sequences**: the order carries information.
- The same input can have many valid outputs (many translations are
  correct).
- Later in the course: recurrent networks, attention and transformers.

<div class="callout good">

A recurring theme: replace hand-designed representations with learned ones,
and let the loss decide what is useful.

</div>

</div>
</div>

---

## Reinforcement learning and science

- **Games** — AlphaGo, Atari, StarCraft. Learn a policy from reward.
- **Robotics** — perception plus control, often learned end to end.
- **Scientific discovery** — protein structure, weather, particle physics,
  materials.
- **Medicine** — mammography screening, tumour detection, segmentation.

<br>

### What these have in common

- A **parametric model** with millions (or billions) of parameters.
- A **differentiable objective** that measures how wrong the model is.
- **Gradient-based optimisation** on lots of data and compute.
- **Representations** that are learned rather than designed by hand.

---

## Before deep learning: hand-crafted features

For decades, computer vision meant **designing features** and then training
a shallow classifier (often an SVM) on top:

| Feature family | Core idea | Weakness |
|---|---|---|
| SIFT | Local gradient histograms at keypoints | Fails on texture-poor or blurry images |
| HOG | Histogram of oriented gradients on a grid | Rigid, sensitive to pose |
| Textons | Quantised local texture responses | Limited vocabulary |
| GIST | Coarse global scene statistics | Ignores small objects |

The pipeline looked like this:

```
image  ->  hand-designed features  ->  classifier  ->  label
```

Every arrow was engineered by a human, and every design choice was tuned
for a particular dataset. **The features did not improve when you gave them
more data.**

---

## ImageNet (2010)

<div class="cols">
<div>

- Images collected from the internet.
- Labels from Amazon Mechanical Turk.
- **1.2 million training images**, 1 000 classes.
- An annual challenge: the ImageNet Large Scale Visual Recognition
  Challenge (ILSVRC).

<br>

This was the first dataset large and diverse enough that **representation
learning** could show its advantage over hand-crafted features. The
benchmark made progress measurable, and the measurement changed the field.

</div>
<div>

<figure>
<img src="assets/01/imagenet.png" alt="A sample of ImageNet classes">
<div class="caption">A sample of ImageNet classes (Karpathy, Stanford).</div>
</figure>

</div>
</div>

---

<figure>

<img src="assets/01/imagenet_chart.svg" alt="Bar chart of ImageNet top-5 error from 2010 to 2015; error drops from 28.2 to 3.57 percent" style="width:96%;height:auto;">

</figure>

---

## The ImageNet moment

- **2012:** AlexNet cuts the top-5 error from 25.8 % to 16.4 %.
- **2014:** GoogLeNet reaches 6.7 % with 22 layers.
- **2015:** ResNet reaches 3.57 % with 152 layers.
- **Depth and data scale together** — and so does the compute.

<br>

The interesting part is not the leaderboard. It is that the winning
systems learned **general-purpose features** that transferred to other
tasks: detection, segmentation, medical imaging, remote sensing. A network
trained on one million images turned out to be a useful starting point for
almost any vision problem.

---

## What happened?

Three things changed at once, and they reinforced each other:

1. **Data.** Labelled datasets became large and diverse (ImageNet, then
   much more).
2. **Compute.** GPUs made the matrix algebra of neural networks cheap;
   training moved from weeks to hours.
3. **Algorithms.** ReLU, dropout, batch normalisation, better
   initialisation and optimisers made deep networks trainable.

A fourth ingredient arrived later and matters just as much:

4. **Software.** Automatic differentiation and deep-learning frameworks
   made experiments reproducible and fast to write.

<div class="callout warn">

No single trick caused the breakthrough. The whole stack improved together,
which is why progress looked sudden from the outside.

</div>

---

## From labelled to unlabelled data

Labels are expensive. Raw data is not.

```
pretrain on unlabelled data  ->  adapt to a task  ->  deploy
   (self-supervised)              (few labels)
```

- **Self-supervised learning** — hide part of the input and predict it:
  masked words, masked image patches, next token.
- **Transfer learning** — fine-tune a pretrained network on a small
  labelled dataset.
- **Zero-shot and few-shot** — describe the task in text and let a large
  model generalise without new labels.

<br>

This is the dominant paradigm today: **pretrain once, adapt many times.**
The frontier has moved from labelled classification to multimodal models
trained on images, text, audio and video together.

---

<figure>

<img src="assets/01/hierarchy.svg" alt="Representation hierarchy from pixels to edges, textures, parts and objects, with increasing abstraction" style="width:100%;height:auto;">

</figure>

---

## Why does deep learning work?

A deep network composes simple transformations:

$$\mathbf{X} \;\longrightarrow\; \mathbf{H}_1 \;\longrightarrow\; \mathbf{H}_2 \;\longrightarrow\; \cdots \;\longrightarrow\; \hat{\mathbf{Y}}$$

- Early layers detect **edges and colours**.
- Middle layers combine them into **textures and parts**.
- Late layers represent **objects and concepts**.

Two consequences:

- **Reuse.** A feature learned for one task is useful for many others, so
  depth gives an exponential saving in parameters compared with a shallow
  network that must memorise every combination.
- **Composition.** Complex functions are built from simple ones, which is
  exactly what the chain rule is good at differentiating.

This is the *representation learning* view: the network learns the features,
not just the classifier on top of them.

---

## Learned features are visualisable

- Filters in the first layers look like **Gabor filters**: oriented edges
  at different scales.
- Deeper filters respond to **textures, object parts and whole objects**.
- The same architecture trained on different data learns different
  features.
- Visualisation methods (saliency, Grad-CAM, feature inversion) let us
  inspect what a network is looking at.

But be careful: a pretty heatmap is **not** an explanation. Visualisation
is evidence, not proof. Later in the course we look at visualisation and
uncertainty quantification more rigorously.

<div class="callout muted">

"Why does it work?" is still an open research question. Depth, data and
optimisation interact in ways we do not fully understand.

</div>

---

## Neural art and generative models

<div class="cols">
<div>

The same learned features can be used to **create** images, not only to
classify them.

- **Style transfer** (Gatys et al., 2015): match the content of one image
  to the style statistics of another.
- **DeepDream**: amplify whatever the network detects.
- **Diffusion models**: learn to reverse a noising process and sample new
  images.

Recognition and generation are two sides of the same coin: both depend on a
representation rich enough to capture what matters in the data.

</div>
<div>

<figure>
<img src="assets/01/neural_art.png" alt="Style transfer applied to a building">
<div class="caption">Style transfer applied to a building (course slides).</div>
</figure>

</div>
</div>

---

## The not-so-good part

- **Black box.** A decision can be hard to explain to a user, a regulator
  or a doctor.
- **Unreliable.** Performance degrades under distribution shift, and small
  adversarial perturbations can flip a prediction.
- **Overconfident.** A softmax score is not a calibrated probability.
- **Expensive.** Training and inference consume energy, data and hardware.
- **Need for theory.** Empirical progress has outpaced our understanding.

A well-known failure mode: an object that is rare in training data, seen
from an unusual angle, can be confidently misclassified. The system has no
way to say *"I have not seen this before"* unless we build that in.

<div class="callout bad">

Part of this course is about closing that gap: uncertainty, robustness,
evaluation and the theory behind the tricks that work.

</div>

---

<!-- _class: compact -->

## Course overview

**Aim**

- Introduce the techniques that underlie modern deep learning.
- Give practical experience: implement the pieces, not just call them.
- Build theoretical understanding and intuition.
- Cover recent concepts, not only the classical ones.

**Curriculum**

- Main textbook: *Dive into Deep Learning*, free online at
  [d2l.ai](https://d2l.ai).
- Primary papers where the textbook has no section.
- These slides.

**Roadmap**

| Block | Topics |
|---|---|
| Foundations | Neurons, backpropagation, convolutional networks |
| Training | Initialisation, optimisation, generalisation |
| Sequence models | RNNs, attention, transformers |
| Generative models | Autoencoders, VAEs, GANs, diffusion |
| Analysis | Visualisation, uncertainty, robustness |

---

## Practical information

**Prerequisites**

- Calculus, linear algebra and basic statistics.
- Image analysis, machine learning or pattern recognition.
- Programming (Python).

**Assessment**

| Component | When | Notes |
|---|---|---|
| Exercises | Weekly | Formative, not graded |
| Mandatory assignment | Weeks 8–9 | No deep-learning frameworks |
| Home exam | Weeks 13–17 | Frameworks allowed |
| Oral exam | Weeks 20–21 | Discussion of the curriculum |

The mandatory assignment asks you to implement layers and gradients
yourself. That is deliberate: once you have written backpropagation by
hand, the frameworks stop being magic.

---

## Next lecture

### Neural networks

- The artificial neuron and its activation function.
- Stacking neurons into layers and networks.
- Softmax and the cross-entropy loss.
- Training by gradient descent.
- Backpropagation, from the chain rule to a working algorithm.

*Reading:* *Dive into Deep Learning*,
[§4.1 Multilayer Perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html).
