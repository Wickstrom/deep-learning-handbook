---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Recurrent Neural Networks, Gated Recurrent Units and Long Short-Term Memory

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 7 · 10 February · under construction*

---

## Lecture outline

- Gated recurrent neural networks
- Attention
- Neural machine translation

---

## Long short-term memory (LSTM)

- Cell state and hidden state
- Forget gate: remove old information
- Input/update gate: add new information
- Output gate: expose part of the cell state
- Gates are learned sigmoid activations
- Addresses vanishing gradients and long-range dependencies
- Downsides: more parameters and compute

---

## Gated recurrent units (GRU)

- Simpler variant of LSTM
- Reset gate and update gate
- Combines forget and input gates
- Fewer parameters than LSTM
- LSTM vs GRU: task- and data-dependent
- xLSTM: recent extension addressing LSTM limitations

---

## Attention

- Store features and retrieve relevant information
- Soft attention: softmax weights over features
- Hard attention: sample a feature
- Weighted average of values
- Applied to image captioning and other tasks

---

## Sequence-to-sequence and neural machine translation

- Encoder-decoder model
- Bottleneck problem: a single fixed-size vector is limiting
- Attention lets the decoder look back at the encoder states
- Learns soft alignments between source and target
- Foundation for later attention-based and transformer models
