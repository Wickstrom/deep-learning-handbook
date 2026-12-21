---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Introduction to Recurrent Neural Networks

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 6 · 5 February · under construction*

---

## Lecture outline

- Recurrent neural networks
- Applications
- Backpropagation through time

---

## Recurrent neural networks

- Hidden state carries information across time steps
- The same cell is reused at every time step
- Unroll the network over a sequence
- Handles variable-length inputs and outputs
- CNN: relationships in space; RNN: relationships in time
- Teacher forcing for training; feedback for generation

---

## Applications

- Language modelling and text generation
- Machine translation
- Speech recognition
- Image captioning
- Visual question answering
- Time-series forecasting

---

## Forward pass and backpropagation through time

- Forward pass: update hidden state and output at each step
- Loss is summed over time steps
- Backpropagation through time (BPTT)
- Truncated BPTT for long sequences
- Skip connections, stacked RNNs and bidirectional RNNs

---

## Gradient problems

- Repeated multiplication through time
- Exploding gradients: large singular values; gradient clipping helps
- Vanishing gradients: small singular values; long dependencies are hard
- Motivation for gated architectures such as LSTM and GRU
