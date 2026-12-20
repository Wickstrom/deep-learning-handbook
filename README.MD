# Deep Learning

Lecture notebooks and slides for the course **FYS-3033 Deep Learning** at UiT
The Arctic University of Norway.

Lecture 1 is written as a [Marimo](https://marimo.io) notebook: the text is
organised as slides, and the figures are live Python — matrices, gradients and
training loops you can inspect and change. Lectures 2 and 3 are
Markdown/[Marp](https://marp.app/) decks. Their interactive demos are Marimo
notebooks exported to WebAssembly and embedded in the slides as iframes. The
two formats will coexist until Lecture 1 is migrated; new lectures use Marp
with iframe demos.

> **🚧 Under construction.** The first three lectures are drafted; Lecture 3 is
> still a work-in-progress Marp deck. Lectures 4–15 have placeholder slide decks
> and exercise sheets in the course plan, and the material is still being
> revised — expect changes.

## 📑 Content

### 1. Introduction to deep learning — 22 January

- What deep learning is, and where it is used
- A short history: hand-crafted features, ImageNet, and the deep learning moment
- Why deep learning works: data, compute, algorithms and learned representations
- From labelled to unlabelled data
- The not-so-good part: black boxes, unreliability and the need for theory
- Course overview and practical information

[![Notebook](https://img.shields.io/badge/-Notebook-blue?logo=marimo&style=flat&labelColor=gray)](notebooks/00/intro.py)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/01-intro.md)

### 2. Neural networks and backpropagation — 22 January

- The supervised learning setup
- The artificial neuron: weights, bias, pre-activation and activation
- Activation functions: linear, sigmoid, tanh and ReLU
- Stacking neurons: why one boundary fails on XOR and how a hidden layer solves it
- Multi-layer networks, softmax and cross-entropy
- Universal approximation
- Forward and backward passes; backpropagation on a computation graph and through a layer
- Layers as modules, automatic differentiation
- Problems with deep networks

Interactive demos:

- **Artificial neuron:** change the weights and bias and watch the decision
  boundary and activation shading update
- **Stacking neurons:** step through the XOR construction with two hidden units

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/02/neural-networks/index.html)
[![Source](https://img.shields.io/badge/-Markdown-lightgrey?logo=markdown&style=flat&labelColor=gray)](slides/02-neural-networks.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/02-neural-networks.md)

### 3. Convolutional neural networks — 27 January

> **Work in progress.** The deck is a Markdown/[Marp](https://marp.app/)
> presentation with two placeholder slides so far, plus interactive slides.

- The convolution operation: move a 3×3 edge detector over a 7×7 input matrix
  and watch the receptive field and the corresponding output value update
- Stride, padding and filter size: change *k*, *p* and *s* to see how they
  affect the output dimensions
- Two placeholder slides for the remaining lecture content

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](https://wickstrom.github.io/deep-learning-handbook/03/cnn/index.html)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/03-convolutional-neural-networks.md)

### 4. Architectures, segmentation and detection — 29 January

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/04-architectures-segmentation-detection.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/04-architectures-segmentation-detection.md)

### 5. Visualization and uncertainty — 3 February

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/05-visualization-and-uncertainty.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/05-visualization-and-uncertainty.md)

### 6. Introduction to recurrent neural networks — 5 February

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/06-recurrent-neural-networks-intro.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/06-recurrent-neural-networks-intro.md)

### 7. Recurrent neural networks, gated recurrent units and long short-term memory — 10 February

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/07-recurrent-neural-networks-gated-recurrent-units-long-short-term-memory.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/07-recurrent-neural-networks-gated-recurrent-units-long-short-term-memory.md)

### 8. Attention and application vision — 12 February

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/08-attention-and-application-vision.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/08-attention-and-application-vision.md)

### 9. Autoencoders — 3 March

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/09-autoencoders.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/09-autoencoders.md)

### 10. Variational autoencoders — 5 March

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/10-variational-autoencoders.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/10-variational-autoencoders.md)

### 11. Generative adversarial networks — 10 March

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/11-generative-adversarial-networks.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/11-generative-adversarial-networks.md)

### 12. Special topics — 12 March

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/12-special-topics.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/12-special-topics.md)

### 13. Initialization, dropout, batch normalization and data augmentation — 17 March

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/13-initialization-dropout-batch-normalization-data-augmentation.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/13-initialization-dropout-batch-normalization-data-augmentation.md)

### 14. Transfer learning and loss surface — 19 March

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/14-transfer-learning-and-loss-surface.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/14-transfer-learning-and-loss-surface.md)

### 15. Repetition — week 15

*Slides and exercises in preparation.*

[![Slides](https://img.shields.io/badge/-Slides-blue?style=flat&labelColor=gray)](slides/15-repetition.md)
[![Exercises](https://img.shields.io/badge/-Exercises-green?logo=jupyter&style=flat&labelColor=gray)](exercises/15-repetition.md)

## 💻 Run the notebooks locally

The repository is packaged with [uv](https://docs.astral.sh/uv/), a single
static binary that installs Python and the project dependencies.

Install uv once, then from the repository root:

```bash
uv sync
uv run marimo edit notebooks/00/intro.py
uv run marimo edit notebooks/02/neuron_demo.py
uv run marimo edit notebooks/02/stacking_demo.py
```

`uv sync` reads `pyproject.toml` and creates a project-local virtualenv with
`marimo`, `numpy` and `matplotlib`. Each notebook and demo also declares its own
dependencies in a PEP 723 header, so running a single notebook needs no prior
`uv sync`.

To preview a Marp deck with live reload while editing text:

```bash
npm ci
npm run preview:02
npm run preview:03
```

The embedded demos are served from the built deck, so the text preview
(`npm run preview:02` or `npm run preview:03`) shows a placeholder instead of the
interactive iframe. To try the interactive slides, build the decks first
(below) and open
<http://localhost:8000/02/neural-networks/> or
<http://localhost:8000/03/cnn/>.

## 🎞 Build the slide decks

The decks can be exported as self-contained pages:

```bash
./scripts/build_decks.sh
python3 -m http.server --directory build 8000
```

Then open <http://localhost:8000>. The build script:

- writes Lecture 1 to `build/00/intro/`;
- exports the Lecture 2 demos to
  `build/02/neural-networks/demos/{neuron,stacking}/`, copies the generated
  figures to `build/02/neural-networks/assets/02/`, and builds
  `slides/02-neural-networks.md` to `build/02/neural-networks/index.html`;
- exports the Lecture 3 demos to `build/03/cnn/demos/` and builds
  `slides/03-convolutional-neural-networks.md` to `build/03/cnn/index.html`;
- checks that every iframe and local image target in the built decks exists;
- copies `index.html` as the landing page.

The build is staged in a temporary directory and replaces `build/` only after
every export and the target check succeed. It runs `npm ci` automatically on the
first build if the Node dependencies are missing.

The Lecture 2 SVG figures are generated from `scripts/figures_02.py`. To
regenerate them:

```bash
uv run python scripts/figures_02.py
```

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
  00/intro.py                  # Lecture 1: Introduction (Marimo deck)
  02/neuron_demo.py            # Lecture 2: interactive neuron demo
  02/stacking_demo.py          # Lecture 2: interactive stacking-neurons demo
  03/convolution_demo.py       # Lecture 3: interactive convolution demo
  03/stride_padding_demo.py    # Lecture 3: stride/padding/filter-size demo
  */layouts/*.slides.json      # Marimo slide layout (Lecture 1)
  */media/                     # Figures used by the notebooks
exercises/
  01-intro.md … 15-repetition.md  # Exercise sheet placeholders
slides/
  02-neural-networks.md        # Lecture 2: Neural Networks and Backpropagation (Marp)
  03-convolutional-neural-networks.md  # Lecture 3: Convolutional Neural Networks (Marp)
  04-…–15-….md                 # Placeholder decks for Lectures 4–15
  assets/02/*.svg              # Generated Lecture 2 figures
scripts/
  build_decks.sh               # Export all decks to build/
  figures_02.py                # Generate the Lecture 2 SVG figures
slide_pdfs/                    # Static PDF exports of the lecture slides
package.json / package-lock.json  # Pinned Marp CLI
index.html                     # Landing page for the exported decks
```

The path numbering now matches the lecture numbers: Lecture 2 lives at
`02/neural-networks/`. The previous `01/neural_networks/` page is retired and
does not redirect.

## ➕ Add a lecture

1. Add the source: a Marp deck at `slides/NN-topic.md`, or a Marimo notebook
   deck at `notebooks/NN/topic.py`. Put any interactive Marimo demos in
   `notebooks/NN/`.
2. Add a build block in `scripts/build_decks.sh` that exports the deck (and
   demos, if any) and copies its local images to the matching `build/NN/.../`
   directory.
3. Reference local images relative to the deck source so the build target check
   can verify them; do not commit external images copied from other sources.
4. Add the lecture to `index.html` and this README (content, layout and
   readings).
5. Run `./scripts/build_decks.sh`, serve `build/` over HTTP, and check every
   slide and interactive demo.

## 📚 Reading

The course follows the free online textbook *Dive into Deep Learning*
([d2l.ai](https://d2l.ai)), cited by section. Primary papers are used where the
textbook has no matching section. The current d2l.ai edition is 2026.12.02.

- Lecture 1: overview; no required reading.
- Lecture 2: §2.1 Linear Regression; §3.1 Softmax Regression; §3.4 Measuring
  Classifiers; §4.1 Multilayer Perceptrons; §4.3 Backpropagation; §4.4 Numerical
  Stability and Initialization; §4.5 Generalization in Deep Learning; §5.1
  Modules and Model Construction; §9.1 Gradient Descent; §9.2 Stochastic
  Gradient Descent; §22.3 The Chain Rule of Calculus for Univariate and
  Multivariate Functions; §22.5 Automatic Differentiation. Primary source for
  universal approximation: Hornik (1991), *Neural Networks* 4(2):251–257.
- Lecture 3: §6 Convolutional Neural Networks.

d2l examples use deep-learning frameworks to illustrate concepts; course
assignments follow the course implementation rules.

## 🙏 Acknowledgements

The structure of this repository and its slide workflow are inspired by the
[Pattern Recognition handbook](https://github.com/Wickstrom/pattern-recognition-handbook)
(FYS-3012) and the
[Time Series Analysis with Python handbook](https://github.com/FilippoMB/python-time-series-handbook).

---

Course material for FYS-3033. Please do not redistribute without permission.
