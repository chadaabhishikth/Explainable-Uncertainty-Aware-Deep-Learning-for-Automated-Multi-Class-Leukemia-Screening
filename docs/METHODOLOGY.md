# End-to-End Methodology (`UA-FSE-OPL-DenseNet`)

**Task:** Automated 5-class leukemia screening and clinical triage on High-Power Field (HPF) peripheral blood smear microscopy images (`AML`, `ALL`, `CLL`, `CML`, `Normal & Reactive`).  
**Dataset:** Syed et al. (Dec 2025, Zenodo `10.5281/zenodo.17814776`), 2,832 Wright–Giemsa–stained HPF images.

---

## Stage 1: Data Auditing, Standardization & Leakage-Free 5-Fold Splitting
1. **Dataset Inventory (Observed on Disk):**
   * `Acute Myeloid Leukemia` (AML, incl. APL/APML): **747** images
   * `Normal & Reactive`: **574** images
   * `Chronic Lymphocytic Leukemia` (CLL): **533** images
   * `Acute Lymphoblastic Leukemia` (ALL): **492** images
   * `Chronic Myeloid Leukemia` (CML): **486** images
   * **Total:** **2,832** images.
2. **Format & Metadata Audit:**
   * Images are mixed `.jpg` and `.png` (e.g., `Normal & Reactive` is ~90% `.png`, `ALL` is ~59% `.jpg`). All images are decoded directly to uncompressed RGB tensors and resized to **$448 \times 448$** (matching Syed et al., 2025) so compression artifacts cannot act as class shortcuts.
   * ~63% of files carry slide/specimen ID prefixes (e.g., `44201231857A_1.jpg`), while 1,040 files (~37%) are named `Image_*` without slide IDs, and 3 prefixes appear across both a leukemia class and `Normal & Reactive`.
3. **Splitting Protocol (5-Fold CV):**
   * Use a **hybrid grouped + stratified 5-fold split**: all images sharing a slide-ID prefix are kept together in the same fold (preventing same-slide leakage), while `Image_*` files without slide IDs are stratified across the 5 folds to preserve class balance.
4. **Stain Normalization & Augmentations:**
   * Apply Macenko/Reinhard stain normalization to reduce dye/lighting variance.
   * Apply geometric augmentations (random flips, $90^\circ$ rotations, mild affine transforms) during training; avoid aggressive hue/saturation jitter that distorts Wright–Giemsa chromatin staining.

---

## Stage 2: RGB-to-HSV Nuclear Isolation Branch
Directly addressing Syed et al.'s (2025) future-work recommendation for cell segmentation:
1. Convert the stain-normalized $448 \times 448$ RGB image to **HSV color space**.
2. Apply adaptive thresholding on Hue/Saturation/Value channels (plus morphological opening/closing) to isolate the dark-purple stained leukocyte nuclei from RBCs and plasma background.
3. Produce a dual-stream nuclear input alongside the full HPF context so the network learns both **nuclear chromatin morphology** and **cell-context density**.

---

## Stage 3: Core Architecture (`UA-FSE-OPL-DenseNet`)
1. **Backbone (`DenseNet-121`):**
   * Uses the same backbone family as Syed et al. (2025) for fair ablation, preserving fine chromatin texture (early layers) and nuclear-to-cytoplasmic ratio (deep layers).
   * Dual-branch feature extraction (full HPF stream + HSV nuclear stream) fused via channel concatenation / projection before classification.
2. **Fuzzy Squeeze-and-Excitation (FSE) Blocks:**
   * Inserted after dense blocks to handle ambiguous, blurry blast borders.
   * Replaces crisp channel gating with a Gaussian membership layer mapping channel descriptors into $[0, 1]$ before channel-wise excitation.
3. **Asymmetric Clinical-Risk + Orthogonal Projection Loss (OPL):**
   * **Asymmetric Cost-Sensitive Cross-Entropy ($\mathcal{L}_{\text{Asym-CE}}$):** Applies a clinical cost matrix $W_{y, \hat{y}}$ that heavily penalizes acute leukemia false negatives—especially predicting `Normal & Reactive` when the true class is `AML` (which includes emergency APL) or `ALL`.
   * **Orthogonal Projection Loss ($\mathcal{L}_{\text{OPL}}$):** Enforces intra-class compactness ($\text{cosine similarity} \to 1$) and inter-class orthogonality ($\text{cosine similarity} \to 0$) on penultimate embeddings to separate `ALL` from `AML`:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Asym-CE}} + \lambda \mathcal{L}_{\text{OPL}}$$

---

## Stage 4: Uncertainty Triage & Grad-CAM++ Explainability
1. **Monte Carlo (MC) Dropout ($T = 20$):**
   * Dropout layers before the classification head remain active at inference for $T = 20$ stochastic forward passes per image.
   * Compute mean class probabilities $\bar{p}_c = \frac{1}{T}\sum_{t=1}^{T} p_{t,c}$ and **predictive entropy**:
     $$H(y \mid x) = -\sum_{c=1}^{C} \bar{p}_c \log(\bar{p}_c + \epsilon)$$
   * **Triage Rule:** If $H(y \mid x) > \tau$, defer the smear to a **hematologist** rather than outputting a high-risk deterministic guess.
2. **Grad-CAM++ Visual Auditing:**
   * Compute positive partial derivatives of the target class score w.r.t. the final dense block feature maps to produce sharp nuclear overlays across both confident calls and deferred/misclassified cases.

---

## Stage 5: Evaluation & Statistical Validation
* **Baselines (exact same 5 folds & 2,832 images):** Vanilla `DenseNet-121` (Syed et al. baseline), `ResNet-50`, `EfficientNet-B0`, and `FSE-OPL-DenseNet`.
* **Classification & Clinical Risk Metrics:** Accuracy, Macro-F1, per-class `ALL F1` and `AML F1`, Sensitivity, Specificity, and Acute False-Negative Rate.
* **Calibration & Triage Metrics:** Expected Calibration Error (**ECE**) and **Risk–Coverage AUC** (measuring accuracy vs. deferral rate across 5%–15% deferral).
* **Ablation & Significance:** Remove HSV branch, FSE blocks, OPL, and Asymmetric Loss individually; run a **two-tailed paired t-test ($p < 0.01$)** across the 5 folds.
