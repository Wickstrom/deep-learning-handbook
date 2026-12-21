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

# Repetition

**FYS-3033 — Deep Learning**

UiT The Arctic University of Norway

*Lecture 15 · Week 15*

---

## Lecture outline

- Neural networks, training and optimization
- Convolutional networks, architectures and vision tasks
- Visualization and uncertainty
- Sequence models, attention and Transformers
- Generative models and special topics
- Loss surface, generalization and exam preparation

---

## Neural networks and training

**Core loop**

- Supervised learning: data, model, prediction, loss and parameter update.
- Regression uses squared error; classification usually uses softmax with cross-entropy.
- Gradient descent updates parameters in the negative gradient direction; mini-batch SGD estimates gradients from small batches.

**Building blocks**

- Neuron: weighted sum of inputs plus bias, passed through an activation.
- Activations: sigmoid and tanh saturate; ReLU is sparse and helps deep networks.
- Multilayer networks stack affine transforms and nonlinearities.
- Universal approximation explains expressivity but not learnability or generalization.
- Depth can represent complex functions exponentially more efficiently than width.

---

## Backpropagation and automatic differentiation

- Forward pass computes and caches intermediate values; backward pass applies the chain rule once per node.
- Computation graphs make shared parameters accumulate gradient contributions.
- Backpropagation is dynamic programming: one backward pass, same asymptotic cost as the forward pass.
- Automatic differentiation records operations and runs reverse-mode differentiation.
- Modules expose a forward contract and a backward contract.
- Numerical gradient checks compare analytic gradients with finite differences on tiny examples; they are slow but catch implementation bugs.
- Problems in deep networks: non-convex optimization, vanishing or exploding gradients, overfitting and the need for regularization.

---

## Optimization review

- Learning rate controls step size: too large diverges or oscillates, too small is slow.
- Schedules: step decay, exponential decay and multiplicative decay; inspect loss curves.
- Preprocessing: zero mean, unit variance and decorrelation (for example PCA) make optimization easier.
- SGD uses mini-batches or single examples; stochasticity lowers cost and can help exploration.
- Momentum smooths noisy gradients; Nesterov momentum looks ahead.
- Adaptive methods: Adagrad (accumulates gradients, can suffer dying dimensions), RMSprop (recent gradients), Adadelta (removes learning rate), Adam (momentum plus adaptive scaling).
- Adam is a strong default; SGD with momentum remains popular in vision; compare on validation data.
- Second-order methods use curvature but are impractical at scale.

---

## Regularization review

- **Initialization:** random weights break symmetry; Xavier suits sigmoid/tanh, He suits ReLU-like activations; keep activation and gradient variance stable.
- **Batch normalization:** normalizes mini-batch activations, adds learnable scale and shift, uses running statistics at evaluation; stabilizes training and improves gradient flow.
- **Dropout:** randomly drops units during training, prevents co-adaptation, acts as an implicit ensemble; inverted dropout scales during training.
- **Monte Carlo dropout:** keep dropout active at test time and average stochastic predictions to estimate uncertainty.
- **Data augmentation:** label-preserving flips, crops, rotations, jitter, noise and colour shifts expand the effective dataset.
- Validate every regularization choice on the validation split, not the test set.

---

## Convolutions and convolutional networks

- **Convolution:** local receptive fields, shared weights, translation equivariance and far fewer parameters than a fully connected layer.
- **Controls:** filter size sets local context; stride controls downsampling; padding controls borders and spatial size; output size must be valid.
- **Channels and filters:** each filter spans all input channels and produces one feature map; a filter bank produces many maps.
- **Pooling:** max or average pooling reduces resolution, increases receptive field and adds tolerance to small shifts.
- **Architecture:** repeated convolution, activation and pooling blocks extract features; dense layers classify.
- **Backpropagation:** gradient with respect to input is a transposed or flipped convolution; filter gradients sum over all spatial positions.
- **Batch normalization and dropout:** standard tools for training deep convolutional networks.

---

## Classification architectures and segmentation

| Family | Key idea |
|---|---|
| LeNet | Early convolutional classifier for digits |
| AlexNet | ReLU, dropout, data augmentation, GPU training |
| VGG | Deep stacks of small 3×3 filters |
| GoogLeNet | Multi-branch inception blocks |
| ResNet | Skip connections for very deep networks |

**Semantic segmentation**

- Pixel-wise classification; end-to-end networks replace hand-crafted pipelines.
- Patch-based methods are intuitive but expensive.
- FCNs replace dense layers with convolutions and restore resolution with upsampling and skip connections.
- Common metrics: pixel accuracy and mean IoU; examples include FCN, SegNet and U-Net.

---

## Detection and open-vocabulary models

**Object detection**

- Single-object detection combines a classification head with a bounding-box regression head.
- Multiple objects: sliding windows and region proposals are intuitive but expensive.
- Two-stage detectors: R-CNN, Fast R-CNN and Faster R-CNN classify and refine proposed regions.
- One-stage detectors: YOLO and SSD predict boxes and classes directly over a grid with anchors.
- Grid outputs encode several boxes and class scores per cell; the design trades speed against accuracy.

**Open-vocabulary models**

- Replace fixed label sets with text-conditioned predictions.
- CLIP-style zero-shot classification compares an image with text prompts.
- Open-set detection and open-vocabulary segmentation extend predictions to novel classes and parts.
- Prompt design, alignment, bias and evaluation on rare concepts remain challenging.

---

## Transfer learning and domain adaptation

- Reuse representations learned on a large source dataset for a new target task.
- **Medium target dataset:** initialize from pretrained weights and fine-tune the whole network.
- **Small target dataset:** freeze the pretrained feature extractor and train a new classifier head.
- **Intermediate:** unfreeze only later layers or use smaller learning rates for pretrained layers.
- Early layers learn generic features such as edges and textures; later layers are more task-specific.
- **Domain shift:** a model trained on one distribution can drop on another, such as SVHN to MNIST.
- Domain adaptation aligns source and target representations, for example with an adversarial discriminator in ADDA.
- **Self-supervised pretraining:** SimCLR, SimSiam and DeepCluster learn transferable features without labels.

---

## Visualization and explanations

- Local explanations explain one prediction; global explanations explain the model.
- Model-aware methods use model internals; model-agnostic methods only need inputs and outputs.
- Inherently interpretable models trade accuracy for simplicity (Occam dilemma).
- Saliency: gradient of class score with respect to the input, obtained in one backward pass.
- Guided backpropagation: block negative gradients through ReLU for sharper maps.
- Occlusion and extremal perturbations: perturb inputs and measure the change in prediction.
- Layer-wise relevance propagation: redistribute output relevance backward layer by layer.
- Class model and feature visualization: optimize inputs to maximize a class score or neuron activation; regularize with smoothing.
- Shattered gradients: gradient visualizations become noisy in deep networks; explanations are approximate and can mislead.

---

## Uncertainty

- Softmax confidence is often poorly calibrated; adversarial examples can flip confident predictions.
- Uncertainty arises from data noise, model uncertainty and distribution shift.
- Bayesian neural networks place distributions over weights; the posterior is intractable and needs approximation.
- Variational inference replaces the posterior with a tractable distribution and minimizes KL divergence.
- Monte Carlo dropout keeps dropout on at test time and interprets prediction spread as uncertainty.
- Monte Carlo BatchNorm, deep ensembles and test-time augmentation are practical alternatives.
- Uncertainty is useful for triage: flag predictions for human review, abstain, or route to a more expensive method.
- Explanations and uncertainty answer different questions — what the model uses vs how reliable it is.

---

## Recurrent networks

- **RNN:** reuses a cell across time; hidden state carries memory; shared parameters handle variable-length sequences.
- Training uses teacher forcing; generation feeds predictions back as input.
- Applications: language modelling, machine translation, speech recognition, image captioning, VQA and time-series forecasting.
- **BPTT:** backpropagation through the unrolled graph; shared parameter gradients accumulate over time.
- Gradient problems: repeated multiplication; singular values greater than one explode, smaller than one vanish; tanh and sigmoid derivatives shrink.
- Remedies: truncated BPTT, gradient clipping, skip connections, stacked RNNs and bidirectional RNNs.
- **LSTM:** cell state plus hidden state; forget, input and output gates; additive cell update preserves long dependencies; more parameters and compute.
- **GRU:** reset and update gates merge forget and input; fewer parameters; task-dependent choice.
- **xLSTM:** exponential gating and new memory structures for parallel computation.

---

## Attention and sequence-to-sequence models

- **Attention:** a query compares with stored keys, softmax weights average the values.
- **Soft attention:** differentiable weighted average.
- **Hard attention:** stochastic sampling of features, non-differentiable and needs reinforcement or relaxation.
- **Image captioning with attention:** CNN feature maps form a grid of features; the decoder attends to image regions while generating words.
- **Sequence-to-sequence:** encoder compresses the source into a fixed-size vector; decoder generates the target.
- **Bottleneck problem:** limited capacity, weak encoder gradients, decoder may ignore the encoder.
- **Attention in machine translation:** decoder scores all encoder states at each step, forms a context vector and learns soft alignments between source and target words.
- This design directly inspired the Transformer.

---

## Transformers

- Replace recurrence with **self-attention**; process all positions in parallel during training.
- Every token forms a query, key and value; attention compares queries with keys and weights the values.
- **Multi-head attention** runs several attention operations with different projections to capture different relations.
- **Positional encoding** supplies order because self-attention is permutation-invariant.
- Encoder and decoder stacks use residual connections and layer normalization; decoder uses masked self-attention and cross-attention.
- Pretraining objectives: masked language modelling and next-token prediction.
- Adaptation: instruction tuning and in-context learning with prompt examples.
- Fewer built-in assumptions about data; the same architecture applies to text, images, audio and multimodal inputs.

---

## Vision Transformers and multimodal models

- **ViT:** split an image into patches, embed each patch linearly, add positional embeddings and a class token, then apply a Transformer encoder.
- ViT has global attention from the first layer but fewer vision priors; it is data-hungry and excels with very large pretraining datasets.
- CNNs have local receptive fields, weight sharing and translation equivariance and converge with less data.
- **Swin Transformer:** local shifted-window attention plus hierarchical patch merging.
- **ConvNeXt:** modernizes CNN design toward Swin while retaining convolutional structure.
- **Multimodal models:** modality-specific encoders plus fusion; fusion may be a linear projection, cross-attention or more complex module.
- Early, intermediate and late fusion trade off cross-modal interaction and modularity.
- **Large vision-language models:** vision encoder, linear projection and a large language model, trained with visual instruction tuning.
- Examples: Flamingo and Perceiver; newer systems handle images, text, audio and video.

---

## Autoencoders

- Encoder maps input to a bottleneck code; decoder reconstructs the input from the code.
- Linear autoencoder with squared error relates to PCA; tied weights reduce parameters.
- A deep nonlinear autoencoder can learn richer codes than PCA for compression, visualization and feature learning.
- **Sparse autoencoder:** L1 penalty encourages only a few active code units.
- **Denoising autoencoder:** reconstruct a clean input from a corrupted input; learn stable structure.
- **Contractive autoencoder:** penalize sensitivity of the code to small input perturbations.
- **Masked autoencoder:** hide patches and reconstruct them; important for large-scale ViT pretraining.
- Variants: convolutional autoencoders for images, recurrent autoencoders for sequences, context encoders for inpainting.
- Layerwise pretraining followed by supervised fine-tuning helps when labelled data is scarce.

---

## Variational autoencoders

- Encoder predicts a distribution over latent variables, usually a Gaussian with mean and variance.
- Sample a latent vector and let the decoder predict a distribution over the input.
- The true posterior and marginal likelihood are intractable for deep networks.
- Maximize the evidence lower bound: a reconstruction term plus a KL term pulling the approximate posterior toward the prior.
- **Reparameterization trick:** draw fixed noise and scale/shift it with encoder parameters so gradients flow through sampling.
- Generation: sample from the prior and decode; interpolation traverses the latent space.
- Conditional VAE conditions the encoder and decoder on labels or attributes.
- beta-VAE weights the KL term to encourage disentangled latent factors; there is a trade-off with reconstruction.

---

## Generative adversarial networks

- Generator maps a noise vector to a sample; discriminator distinguishes real data from generated samples.
- Minimax game: discriminator maximises classification accuracy, generator tries to fool it.
- Training alternates updates with real and fake batches; gradients flow through the discriminator to the generator.
- Instability: oscillation instead of convergence, mode collapse, one player overpowering the other, sensitive hyperparameters.
- Improvements: WGAN and earth mover distance, DCGAN guidelines, progressive growing, latent interpolation and conditional generation.
- SRGAN produces photo-realistic super-resolution and avoids overly smooth pixel-wise reconstructions.
- GANs have no explicit likelihood and evaluation is partly subjective.
- Compared with VAEs: sharper samples, but harder optimization and no encoder/approximate density.

---

## Diffusion models

- Generative modelling landscape: VAEs, GANs, flows and diffusion models.
- **Forward process:** gradually add Gaussian noise to data until it becomes approximately simple noise.
- **Reverse process:** learn to denoise step by step with a neural network, starting from noise and ending at data.
- Training uses an evidence lower bound similar to the VAE; in practice fix the noise schedule and predict the added noise.
- Noise prediction connects to denoising score matching and Langevin dynamics.
- Strengths: high sample quality, good likelihoods and flexible conditioning.
- Weaknesses: many sequential denoising steps, slow sampling and high training cost.
- Applications: conditional image generation and reconstruction of under-sampled MRI scans.

---

## Vision-language models and CLIP

- Vision and language are broad, complementary modalities; joint models create a shared image-text representation space.
- Encoders transform images and text into representations; raw data is high-dimensional, redundant and hard to compare.
- Fusion captures redundancy, semantic overlap and synergy; simple linear projection or cross-attention.
- Early fusion combines low-level features; late fusion combines decisions; intermediate fusion balances the two.
- Large vision-language models connect a vision encoder, linear projection and language model; visual instruction tuning enables dialogue about images.
- **CLIP:** align matching image-text pairs against mismatched pairs in a batch, trained from scratch on hundreds of millions of pairs.
- Zero-shot classification compares an image embedding with text prompts for candidate classes.
- Open alternatives such as LAION-400M support reproducible research; training objectives include supervised, contrastive, reconstruction and masked modelling.

---

## Modality gap, object bias and information imbalance

- **Modality gap:** image and text embeddings occupy separate regions of the joint space, even at initialization.
- **Cone effect:** embeddings are narrow in high-dimensional space; the cone grows with depth and nonlinearity and is much less apparent in linear models.
- Cosine similarity between representations tends to increase in deeper layers.
- Contrastive optimization preserves the modality gap; manually shifting embeddings shows an unclear effect on zero-shot accuracy.
- **Object bias:** vision-language models are stronger on objects than on attributes such as colour or material.
- **Information imbalance:** captions are sparse and focus on salient objects, creating an imbalance between image and text.
- Contrastive learning balances alignment and uniformity; when alignment is difficult, uniformity may dominate and preserve the gap.
- Information imbalance is proposed as a common cause of modality gap and object bias.
- The gap may act as a mechanism for representing uncertainty — still an active research question.

---

## Loss surface

- Deep networks are highly non-convex, yet gradient descent often finds good solutions.
- In high dimensions, critical points are predominantly saddle points or flat regions; many local minima have similar loss.
- Over-parameterization creates many paths and smooths the landscape.
- Skip connections make loss surfaces smoother and ease optimization.
- Layer width and batch size affect landscape geometry and trainability.
- The optimizer carries an implicit bias toward certain solutions.
- Loss-landscape visualization is a tool for intuition, not a proof.
- Understanding why deep networks optimize well is still an active research area.

---

## Generalization

- Goal: minimize expected risk on unseen data, not training error.
- Overfitting: training error falls while validation error rises. Underfitting: both errors are high.
- Keep the test set untouched until final evaluation.
- Classical theory: VC dimension measures capacity through shattering; bounds combine training error, hypothesis complexity and sample size.
- Linear classifiers in two dimensions have VC dimension 3; in d dimensions, linear classifiers have VC dimension d + 1.
- Classical bounds are loose for deep networks: they can fit random labels yet generalize on real data.
- Tighter validation-based bounds and implicit-bias analyses try to explain the gap.
- The role of gradient descent, activation functions and architecture in generalization remains debated.

---

## Exam preparation

**Review checklist**

- Can you explain every term in the central equations — loss, gradient, convolution, ELBO, GAN objective — in words?
- Can you compare methods and say when each is appropriate?
- Can you derive the key results from the exercises: backpropagation, convolution gradients, He initialization, VAE bound, reparameterization, optimal discriminator?
- Can you implement a small layer or training loop and verify it with a gradient check?
- Can you interpret training curves, confusion matrices, saliency maps and uncertainty estimates?

**Practice**

- Work through the understanding exercises without notes.
- Implement the practical exercises and write short reports with plots and error analysis.
- Review old exam-style questions, discuss trade-offs and bring questions to the review session.

<div class="callout good">

A good answer explains the intuition, the assumptions and the trade-offs — not just the final formula.

</div>
