# Implementation Blueprint (`UA-FSE-OPL-DenseNet`)

## 1. Local Environment & Dataset Audit
* **Verified Python Environment:** `Python 3.14.3`, `torch 2.14.0+cpu`, `torchvision`, `opencv-python` (`cv2`), `Pillow`, `scikit-learn`, `scipy`, `numpy`.
  * *Compute Note:* Local PyTorch is CPU-only (`cuda: False`). Use local CPU for dataset auditing, preprocessing tests, and smoke tests; run full 5-fold training across baselines and ablations on a CUDA GPU (e.g., Colab/Kaggle/institutional GPU).
* **Dataset Location:** `Leukemia_Peripheral_Smear_HPF_Dataset/Leukemia_Peripheral_Smear_HPF_Dataset/`
  * `Acute Myeloid Leukemia` (747) | `Normal & Reactive` (574) | `Chronic Lymphocytic Leukemia` (533) | `Acute Lymphoblastic Leukemia` (492) | `Chronic Myeloid Leukemia` (486) — **2,832 total**.
  * **Splitting Rule:** Keep slide-ID prefix groups (e.g., `44201231857A`) together in the same fold, and stratify the 1,040 `Image_*` files (which lack slide IDs) evenly across the 5 folds.

---

## 2. Target Repository Layout
```text
├── configs/
│   └── default.yaml              # Paths, 5-class labels, cost matrix, λ_OPL, T=20
├── docs/
│   ├── METHODOLOGY.md
│   ├── NOVELTY.md
│   ├── RESEARCH_GAPS.md
│   └── IMPLEMENTATION.md
├── src/
│   ├── data/
│   │   ├── audit_dataset.py      # Verify integrity, resolutions, prefixes; build 5-fold CSV
│   │   ├── stain_norm.py         # Macenko / Reinhard stain normalization
│   │   ├── hsv_mask.py           # RGB-to-HSV leukocyte nuclear isolation
│   │   └── dataset.py            # PyTorch Dataset (448x448 RGB + nuclear stream)
│   ├── models/
│   │   ├── fse.py                # Fuzzy Squeeze-and-Excitation (Gaussian membership)
│   │   ├── ua_fse_opl_densenet.py# Dual-stream DenseNet-121 + FSE + MC Dropout head
│   │   └── baselines.py          # Vanilla DenseNet-121, ResNet-50, EfficientNet-B0, FSE-OPL-DenseNet
│   ├── losses/
│   │   ├── asymmetric_ce.py      # Clinical-risk cost-sensitive cross-entropy
│   │   └── opl.py                # Orthogonal Projection Loss + combined L_total
│   ├── eval/
│   │   ├── mc_triage.py          # T=20 MC Dropout inference, entropy, ECE, Risk-Coverage
│   │   ├── gradcam_pp.py         # Grad-CAM++ nuclear overlays & 3-panel visual grids
│   │   └── stats.py              # 5-fold aggregation & paired t-test (p < 0.01)
│   ├── train.py                  # Unified 5-fold trainer & checkpointing
│   └── evaluate.py               # Run baselines, ablations, triage curves, and tables
├── PROJECT_PLAN.md
└── README.md
```

---

## 3. Key Module Specifications

### A. Preprocessing (`src/data/`)
* **Input Standardization:** Decode `.jpg`/`.png` to RGB, resize to $448 \times 448$, apply stain normalization (`stain_norm.py`), and normalize with ImageNet channel statistics.
* **HSV Nuclear Mask (`hsv_mask.py`):** Convert normalized RGB to HSV, threshold purple-violet chromatin hue/saturation/value bands, clean with $3 \times 3$ morphological opening/closing, and output the isolated nuclear RGB/mask tensor.

### B. Model & Losses (`src/models/`, `src/losses/`)
* **FSE Block (`fse.py`):** Global average pooling $\to$ Gaussian membership $\mu(z) = \exp\left(-\frac{(z - c)^2}{2\sigma^2}\right)$ in $[0, 1]$ $\to$ FC excitation $\to$ channel scaling.
* **Asymmetric Cost Matrix (`asymmetric_ce.py`):** Weight acute leukemia false negatives (`AML`/`ALL` misclassified as `Normal & Reactive`) at a higher penalty (e.g., $3.0\times$–$5.0\times$) than chronic/reactive confusions, tuned on validation folds.
* **OPL (`opl.py`):** $\mathcal{L}_{\text{OPL}} = (1 - s_{\text{pos}}) + |s_{\text{neg}}|$ on $L_2$-normalized penultimate embeddings, combined as $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Asym-CE}} + \lambda \mathcal{L}_{\text{OPL}}$ (e.g., $\lambda = 0.5$).
* **MC Dropout Head:** `nn.Dropout(p=0.3)` kept in `.train()` mode during inference while BatchNorm stays in `.eval()` mode.

### C. Uncertainty Triage & XAI (`src/eval/`)
* **MC Triage (`mc_triage.py`):** Run $T=20$ passes per test image; compute $\bar{p}$, predictive entropy $H(y\mid x)$, **ECE** (15 bins), and **Risk–Coverage AUC** across deferral thresholds $\tau$ (5%–15% deferral).
* **Grad-CAM++ (`gradcam_pp.py`):** Hook final `DenseBlock` activations and gradients to export *(Original Smear \| HSV Nuclear Mask \| Grad-CAM++ Heatmap)* grids for both confident predictions and deferred/misclassified cases.

---

## 4. Recommended Implementation Order
1. **`src/data/audit_dataset.py`**: Scan all 2,832 images, log dimensions/corruptions, and write `splits/folds_5.csv`.
2. **`src/data/stain_norm.py` + `hsv_mask.py` + `dataset.py`**: Verify tensor shapes and visual nuclear masks on sample images from all 5 classes.
3. **`src/models/baselines.py` + `train.py`**: Run `DenseNet-121` baseline on Fold 0 first to confirm pipeline convergence.
4. **`src/models/fse.py` + `ua_fse_opl_densenet.py` + `losses/`**: Train `UA-FSE-OPL-DenseNet` across all 5 folds.
5. **`src/eval/`**: Generate classification tables, acute FN drop, ECE, Risk–Coverage curves, paired t-tests, and Grad-CAM++ grids.
