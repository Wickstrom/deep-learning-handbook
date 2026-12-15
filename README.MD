# Deep Learning

Lecture notebooks for the course **FYS-3033 Deep Learning** at UiT The Arctic
University of Norway.

Lectures 1 and 2 are written as [Marimo](https://marimo.io) notebooks: the text
is organised as slides, and the figures are live Python — matrices, gradients
and training loops you can inspect and change. Lecture 3 is being trialled as a
Markdown/[Marp](https://marp.app/) deck, with its interactive demo exported from
a Marimo notebook and embedded in the slide.

> **🚧 Under construction.** This repository currently covers the first two
> lectures, plus a work-in-progress Marp deck for Lecture 3. Exercise notebooks
> and the remaining lectures are not written yet, and the material is still
> being revised — expect changes.

## 📑 Content

### 1. Introduction to deep learning

- What deep learning is, and where it is used
- A short history: hand-crafted features, ImageNet, and the deep learning moment
- Why deep learning works: data, compute, algorithms and learned representations
- From labelled to unlabelled data
- The not-so-good part: black boxes, unreliability and the need for theory
- Course overview and practical information

[![Notebook](https://img.shields.io/badge/-Notebook-blue?logo=marimo&style=flat&labelColor=gray)](notebooks/00/intro.py)

### 2. Neural networks

- The supervised learning setup
- The artificial neuron and activation functions
- Stacking neurons: from linear boundaries to hidden representations
- Multi-layer networks, softmax and cross-entropy
- Universal approximation
- Training by gradient descent
- Backpropagation through a computation graph and through a layer
- Putting it together: a NumPy MLP trained on a two-arm spiral

[![Notebook](https://img.shields.io/badge/-Notebook-blue?logo=marimo&style=flat&labelColor=gray)](notebooks/01/neural_networks.py)

### 3. Convolutional neural networks

> **Work in progress.** The deck is a Markdown/[Marp](https://marp.app/)
> presentation with two placeholder slides so far, plus one interactive slide.

- The convolution operation: move a 3×3 edge detector over a 7×7 input matrix
  and watch the receptive field and the corresponding output value update
- Stride, padding and filter size: change *k*, *p* and *s* to see how they
  affect the output dimensions
- Two placeholder slides for the remaining lecture content

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/03/cnn/index.html)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/03-cnn.md)

## 💻 Run the notebooks locally

The repository is packaged with [uv](https://docs.astral.sh/uv/), a single
static binary that installs Python and the project dependencies.

Install uv once, then from the repository root:

```bash
uv sync
uv run marimo edit notebooks/00/intro.py
uv run marimo edit notebooks/01/neural_networks.py
```

`uv sync` reads `pyproject.toml` and creates a project-local virtualenv with
`marimo`, `numpy` and `matplotlib`. Each notebook also declares its own
dependencies in a PEP 723 header, so running a single notebook needs no prior
`uv sync`.

To preview the Lecture 3 Markdown deck with live reload while editing text:

```bash
npm ci
npm run preview
```

The embedded convolution demo is served from the built deck, so to try the
interactive slide build the decks first (below) and open
<http://localhost:8000/03/cnn/>.

## 🎞 Build the slide decks

The decks can be exported as self-contained pages:

```bash
./scripts/build_decks.sh
python3 -m http.server --directory build 8000
```

Then open <http://localhost:8000>. The build script writes the Marimo decks to
`build/00/intro/` and `build/01/neural_networks/`, exports the interactive demos
to `build/03/cnn/demos/`, and builds the Marp deck to `build/03/cnn/index.html`
(it runs `npm ci` automatically on the first build if the Node dependencies are
missing). It also copies the figures and adds `index.html` as a landing page.

A GitHub Actions workflow (`.github/workflows/build-decks.yml`) builds the same
artifacts on every push, publishes them to GitHub Pages, and uploads them as a
downloadable archive.

## 🌐 Online slides

The decks are deployed to GitHub Pages:

**<https://wickstrom.github.io/deep-learning-handbook/>**

> **Note on privacy.** The repository is private, but GitHub Pages sites are
> publicly readable. Links to the deployed slides can be shared with anyone,
> and search engines may index them. Keep that in mind before the material is
> ready for students outside the course.

## 🗂 Repository layout

```
notebooks/
  00/intro.py                  # Lecture 1: Introduction
  01/neural_networks.py        # Lecture 2: Neural networks
  03/convolution_demo.py       # Lecture 3: interactive convolution demo
  03/stride_padding_demo.py    # Lecture 3: stride/padding/filter-size demo
  */layouts/*.slides.json      # Marimo slide layout
  */media/                     # Figures used by the notebooks
slides/
  03-cnn.md                    # Lecture 3: Convolutional Neural Networks (Marp)
slide_pdfs/                    # Original lecture slides (PDF)
scripts/build_decks.sh         # Export all decks to build/
package.json / package-lock.json  # Pinned Marp CLI
index.html                     # Landing page for the exported decks
```

## 📚 Reading

The course follows the optional textbook *Deep Learning* by Goodfellow, Bengio
and Courville (MIT Press, 2016), available free at
[deeplearningbook.org](https://www.deeplearningbook.org).

- Lecture 1: no required reading; the lecture is an overview.
- Lecture 2: Chapter 6, *Deep Feedforward Networks*.
- Lecture 3: Chapter 9, *Convolutional Networks*.

## 🙏 Acknowledgements

The structure of this repository and its slide workflow are inspired by the
[Pattern Recognition handbook](https://github.com/Wickstrom/pattern-recognition-handbook)
(FYS-3012) and the
[Time Series Analysis with Python handbook](https://github.com/FilippoMB/python-time-series-handbook).

---

Course material for FYS-3033. Please do not redistribute without permission.
