---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Lecture 7 — Recurrent Neural Networks, Gated Recurrent Units and Long Short-Term Memory**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Scaffold — exercises to be developed.*

## Understanding exercises

- **LSTM:** explain the cell state and the forget, input and output gates; describe how they help with long-range dependencies.
- **GRU and xLSTM:** explain reset and update gates, compare GRU with LSTM, and discuss parameter counts and xLSTM extensions.
- **Attention:** distinguish soft and hard attention; explain attention weights and the weighted average of values.
- **Attention for captioning:** explain how attention links image regions to generated words.
- **Sequence-to-sequence:** explain the encoder-decoder architecture and the fixed-size bottleneck problem.
- **Neural machine translation:** explain how attention lets the decoder revisit encoder states and learn alignments.

---

## Practical exercises

- Implement forward passes for an LSTM cell and a GRU cell; verify output shapes and gate behaviour.
- Train a character-level text generator or sequence model with LSTM and GRU; compare with a vanilla RNN.
- Build a small attention-based sequence-to-sequence model for a toy translation or captioning task and visualize attention weights.
