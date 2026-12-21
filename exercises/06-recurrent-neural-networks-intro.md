---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 6 — Introduction to Recurrent Neural Networks**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **RNN forward pass:** write the recurrent cell update and explain the hidden state; unroll it over a sequence.
- **Sequence modelling:** explain how RNNs handle variable-length inputs and outputs, and compare spatial convolutions with temporal recurrence.
- **Training modes:** explain teacher forcing and autoregressive/generative mode.
- **Applications:** describe RNN use in language modelling, machine translation, speech, captioning, visual question answering and time-series forecasting.
- **Backpropagation through time:** derive gradients through the recurrence and explain truncated BPTT.
- **Gradient problems:** explain vanishing and exploding gradients, gradient clipping, and the motivation for skip connections, stacked RNNs and bidirectional RNNs.

---

## Practical exercises

- Implement a vanilla RNN cell with forward and backward passes in NumPy and verify gradients numerically.
- Train a character-level language model or a time-series forecaster; compare different sequence lengths and gradient-clipping settings.
- Optional: build a small CNN plus RNN captioning model on a toy image-caption dataset.
