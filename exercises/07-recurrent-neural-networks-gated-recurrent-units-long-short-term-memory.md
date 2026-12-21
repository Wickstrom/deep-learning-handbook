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

*Scaffold — exercises from the provided exercise bank.*

---

## Understanding exercises

- **Attention and sequence-to-sequence:** describe the attention mechanism and how it can be used for the sequence-to-sequence task (neural machine translation). *(HomeExam1/RNN)*
- **Vanishing gradients and gating:** describe the vanishing gradient problem for RNNs and how gated RNNs such as LSTMs and GRUs address it. *(HomeExam1/RNN — also on Lecture 6)*

*Not covered by the provided exercises: GRU equations, gate comparisons and attention for image captioning.*

---

## Practical exercises

- **LSTM layer:** fill in the forward and backward pass for a single time step of `LSTMLayer` using NumPy `tanh` and the provided stable sigmoid; run the gradient checks in `problem2.py`. *(HomeExam1/RNN, mandatory_assignment)*
- **Character-level text generation:** train and run the LSTM model on the Shakespeare quotes or Donald Trump tweets via `problem2.py`; include a sample of generated text. *(HomeExam1/RNN)*

*No provided practical exercise on GRUs or attention-based sequence-to-sequence models.*
