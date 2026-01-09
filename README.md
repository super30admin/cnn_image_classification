# Week 8 — Day 3: CNN Lab — Image Classification (Transfer Learning Workflow)

## Goal
Practice an end-to-end *vision* workflow that resembles transfer learning:
- build a frozen “backbone” feature extractor
- train a lightweight classifier head
- compare against training from scratch baselines

Because this repo is dependency-light, we simulate a pretrained CNN backbone using **unsupervised patch pretraining**:
- learn convolution filters by clustering image patches (k-means)
- freeze these filters
- train a classifier on top

## Outcome
By the end you will be able to:
- Implement a small conv feature extractor (conv → ReLU → pool → flatten)
- Learn conv filters from data using patch k-means (unsupervised “pretraining”)
- Compare:
  - raw pixels baseline
  - random conv features
  - k-means pretrained conv features
- Reason about why pretrained features help in low-data regimes

## How to Start
Open:
- `cnntf_student_lab.ipynb`

Run cells top-to-bottom.

## Lab Rules
- No hardcoding outputs.
- Deterministic seeds.
- Keep shapes explicit and assert them.

## Dataset + Why
We use `sklearn.datasets.load_digits`:
- built-in (no downloads)
- 8×8 grayscale images

We intentionally create a small labeled target train set to show the benefit of better features.

## Out of Scope
- End-to-end training of CNN filters via backprop
- Real ImageNet pretraining
- PyTorch/TensorFlow

---

## Sections / Tasks (Student Notebook)

### Section 0 — Data + baselines
- Raw pixels + LogisticRegression baseline.

### Section 1 — CNN feature extractor (frozen)
- Implement `conv2d_forward` + `maxpool2d_forward`.
- Build `extract_conv_features(X_img, filters)`.

### Section 2 — Random conv features
- Use random filters and train LogisticRegression on extracted features.

### Section 3 — “Pretrained” conv features via patch k-means
- Extract many 3×3 patches from training images.
- Run k-means to learn `n_filters` patch centroids.
- Use centroids as conv filters.

### Section 4 — Compare in low-data regime
- Use a small labeled subset (e.g., 200 samples) and compare validation accuracy.

---

## Checkpoint Questions
1. Why can unsupervised pretraining still help supervised classification?
2. Why do frozen backbones help most when labeled data is scarce?
3. What kinds of invariances does conv+pool introduce?
4. Why might random conv filters work surprisingly well sometimes?

## Submission Expectations
- Completed notebook
- Short answers to checkpoint questions

## Stretch Problems
- Add augmentation from Day 2 to the labeled target training set.
- Try different patch sizes (5×5) and see performance.
- Add a second conv+pool stage (still frozen).
