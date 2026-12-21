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
  .callout {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Exercises

**Visualization and Uncertainty**

FYS-3033 — Deep Learning · UiT The Arctic University of Norway

*Lecture 5*

---

## Understanding 1 — Explanations and saliency

1. **Local vs global:** explain one approach that can interpret a specific prediction of a deep learning model and one approach that can interpret the model as a whole.
2. **XAI methods:** briefly describe the purpose of explainable AI (XAI), and briefly describe **one** of:
   - Saliency
   - GRAD-CAM
   - SmoothGrad
   - LIME
3. **Backpropagation for visualization:** explain how backpropagation can be used to visualize and understand a prediction, and how **guided backpropagation** alters backpropagation.

---

## Understanding 2 — Uncertainty

1. **Dropout and uncertainty:** explain Dropout, how it can model uncertainty through Monte Carlo Dropout, and its role in Bayesian deep learning.
2. **Uncertainty methods:** briefly describe **one** of:
   - Monte Carlo Dropout
   - Monte Carlo BatchNorm
   - Ensembles
   - Test-Time Augmentation
3. **Entropy:** for a mean softmax output $\hat{\mathbf{y}}$ with $C$ classes, the entropy is

   $$H(\hat{\mathbf{y}}) = -\sum_{i=1}^{C} \hat{y}_i \log \hat{y}_i.$$

   Explain why this entropy can be interpreted as uncertainty.

---

## Practical 1 — VGG16 explanations

Use a pretrained VGG16 classifier trained on ImageNet and the provided test images.

1. Implement VGG16 and load ImageNet weights. Describe the network and your implementation, report validation accuracy, and describe improvements and why they would help.
2. For the 5 test images, report the top-5 predictions and discuss the results.
3. Produce **class saliency maps** for the predicted class of each image; visualize and discuss.
4. Repeat with **guided backpropagation**; visualize and discuss the differences.
5. Compute predictive uncertainty for the same 5 images using Monte Carlo Dropout; discuss the results.

---

## Practical 1 — Class model visualization

Produce **class model visualizations** for 3 random classes of your choice.

- Optimize an input image by gradient ascent to maximize the chosen class score.
- Regularize by convolving the generated map with a Gaussian kernel every $k=5$ steps.
- Visualize the obtained maps both **with** and **without** the Gaussian smoothing.
- Discuss the differences and the effect of the regularization.

---

## Practical 2 — Traffic signs and backdoors

1. Train a ResNet-18 on the provided traffic-sign data without pretrained weights (Torchvision-style models are allowed).
   - Split the `train` folder into an 80/20 stratified train/validation split per class.
   - Describe the network and implementation; report training and validation accuracy.
2. Evaluate on the provided `test` folder, both quantitatively and qualitatively, and compare with validation performance.
3. For the class where the model fails on the test set:
   - Produce **class saliency maps** for 10 training images and comment on what the model focuses on.
   - Perform an **occlusion analysis** with a $10\times10$ occluding patch on the same images and comment on the results.
4. Based on your observations, propose a modification of the training data to remove the backdoor.
5. Retrain on the modified data and report the new test results.
6. Repeat the saliency and occlusion analyses for the new model on the same images and discuss.

---

## Practical 3 — Outlier detection with MC Dropout

Use a dropout-enabled image classifier (trained on planes, ships and trucks) on the provided evaluation data.

- Labeled new evaluation data: 1600 images of size $96\times96$, containing the three known classes and an unwanted **bird** class.
- Unlabeled evaluation data: 1600 images containing both known and unwanted classes.

**Method:** for each image, perform 10 forward passes with Dropout enabled; compute the mean softmax output $\hat{\mathbf{y}}$ and its entropy $H(\hat{\mathbf{y}})$.

**Tasks:**

- Explain why entropy of the mean softmax output indicates uncertainty.
- Plot histograms of entropy for known classes and for the unwanted class; mark both means and discuss.
- Choose a threshold that detects as many unwanted images as possible while removing as few known images as possible. Report the detected and removed counts.
- Optional: apply the threshold to the unlabeled set and predict known vs unknown.

---

## Practical 4 — From CT explanations to segmentation

Use your trained CT classifier (Lecture 4) and the validation images with pixel-wise labels.

1. Choose one XAI method and implement it.
2. Explain the tumor predictions for 5 validation images with visualizations; discuss the results.
3. Propose a way to turn the explanations into binary pixel-wise predictions for liver and tumor.
4. Evaluate overlap with the ground-truth labels using **IoU** for both classes across the validation set.
5. Show examples with good overlap and examples with bad overlap.

---

## Practical 5 — Uncertainty on text

Use a news-classification model (Lecture 8 practical) and one uncertainty method: MC Dropout, MC BatchNorm, Ensembles or Test-Time Augmentation.

- Generate uncertainty estimates for the model's predictions.
- Propose a way to use the uncertainty estimates to flag predictions for human review.
- Show examples of flagged inputs and discuss why the model appears uncertain.
- Discuss the trade-off between the number of flagged predictions and the reliability of the remaining predictions.
