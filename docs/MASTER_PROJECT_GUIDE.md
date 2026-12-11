# Master Project Guide: `UA-FSE-OPL-DenseNet`

**Title:** *Uncertainty-Aware and Explainable Neuro-Fuzzy DenseNet for Automated Multi-Class Leukemia Screening on High-Power Peripheral Blood Smears*  
**Dataset:** `Leukemia_Peripheral_Smear_HPF_Dataset` (2,832 HPF images, 5 classes, Zenodo DOI `10.5281/zenodo.17814776`)  
**Primary Base Paper:** Syed et al. (*JMAI*, 2025, `10.21037/jmai-24-74`)

---

## 1. What Are We Going to Do? (Project Scope)

We are building **`UA-FSE-OPL-DenseNet`**, an end-to-end, clinical-risk-aware, explainable deep learning triage system for peripheral blood smear (PBS) microscopy images.

Instead of a simple black-box classifier, the system has two tightly coupled halves:
1. **Objective 1 — "The Eyes" (5-Class Subtype Classification):** Accurately classify high-power field (HPF) blood smears into:
   - `Acute Myeloid Leukemia` (**747** images — includes APL/APML)
   - `Normal & Reactive` (**574** images — includes healthy & reactive infection smears)
   - `Chronic Lymphocytic Leukemia` (**533** images)
   - `Chronic Myeloid Leukemia` (**486** images)
   - `Acute Lymphoblastic Leukemia` (**492** images)
   *(Total: **2,832** images)*
2. **Objective 2 — "The Safety Brake" (Clinical-Risk Triage & Explainability):**
   - Penalize dangerous acute leukemia misses (`AML`/`ALL` $\to$ `Normal & Reactive`) via an **Asymmetric Clinical-Risk Loss**.
   - Run **Monte Carlo (MC) Dropout ($T = 20$)** at test time to measure **Predictive Entropy** and defer the most uncertain smears to a human hematologist.
   - Generate **Grad-CAM++** heatmaps (`Original Smear | HSV Nuclear Mask | Grad-CAM++`) to prove the model focuses on leukemic blast nuclei rather than staining artifacts.

---

## 2. Why Are We Doing This? (Clinical & Economic Motivation)

1. **The Clinical Bottleneck:** Manual microscopy is slow, fatiguing, and suffers from high inter-observer variability.
2. **The "Reactive" Mimicry Trap:** Severe infections produce reactive lymphocytes that closely resemble leukemic blasts, causing false alarms and unnecessary referrals.
3. **The Healthcare Cost Gap (India):**
   - Routine CBC / peripheral blood smear: **₹150 – ₹1,500**
   - Confirmatory Flow Cytometry: **₹7,490 – ₹18,900**
   - Molecular / PCR Panels: **₹7,900 – ₹30,000+**
   - *Journal-Safe Claim:* We **do not** claim to replace Flow Cytometry or PCR (which detect surface CD markers and DNA mutations). Instead, we act as a **zero-hardware automated triage gatekeeper** that filters out `Normal & Reactive` false alarms, narrows confirmatory panels across the 5 classes, and flags ambiguous slides for specialist review.
4. **The Base Paper's Exact Unsolved Problem:** Syed et al. (*JMAI*, 2025) achieved 92% accuracy on 3-class screening (`Acute`, `Chronic`, `No Leukemia`) using `DenseNet-121`, but dropped to **70% accuracy (77% F1-score)** on the 5-class task (`ALL F1 = 0.36`, `AML F1 = 0.57`) and called for nuclear segmentation and human-in-the-loop AI.

---

## 3. How Are We Going to Do It? (Full Methodology)

### Stage 1: Data Audit & Leakage-Free 5-Fold Splitting
- Audit all 2,832 images in `Leukemia_Peripheral_Smear_HPF_Dataset/Leukemia_Peripheral_Smear_HPF_Dataset/` for corrupted files, resolution differences, and filename prefixes.
- **Leakage Prevention:** Group images sharing a slide-ID prefix (e.g., `44201231857A`) into the **same fold**, and stratify the `Image_*` files (which lack slide IDs) evenly across all 5 folds.

### Stage 2: Stain Normalization & Dual-Stream HSV Nuclear Isolation
- **Stain Normalization (Macenko / Reinhard):** Standardizes Wright–Giemsa dye and lighting variations across slides so the CNN learns morphology, not lab dye color.
- **RGB-to-HSV Nuclear Masking:** Converts normalized RGB images to HSV space, thresholds the dark purple-violet leukocyte chromatin band, and applies $3 \times 3$ morphological opening/closing to isolate the cell nuclei against a black background.
- **Dual-Branch Input ($448 \times 448$):** Feeds the **full normalized smear** into the primary `DenseNet-121` branch (cytoplasmic context) and the **isolated nuclear image** into a lightweight/shared secondary branch (chromatin texture & nuclear contour), then fuses their feature maps before the classification head.

### Stage 3: Backbone + Fuzzy Squeeze-and-Excitation (FSE)
- **Backbone (`DenseNet-121`):** Dense connections preserve fine chromatin texture (early layers) and nuclear-to-cytoplasmic shape (deep layers) simultaneously.
- **Fuzzy SE (FSE) Blocks:** Replaces rigid channel-attention thresholds with smooth Gaussian membership functions:
  $$\mu(z) = \exp\!\left(-\frac{(z - c)^2}{2\sigma^2}\right) \in [0, 1]$$
  so blurry, overlapping cell boundaries are weighted gracefully before channel excitation.

### Stage 4: Joint Optimization (`Asymmetric CE + OPL`)
- **Asymmetric Clinical-Risk Cross-Entropy ($\mathcal{L}_{\text{Asym-CE}}$):** Applies a cost-sensitive penalty matrix so misclassifying `AML` (which includes emergency APL) or `ALL` as `Normal & Reactive` incurs a $3.0\times$–$5.0\times$ higher loss penalty.
- **Orthogonal Projection Loss ($\mathcal{L}_{\text{OPL}}$):** Enforces geometric separation on $L_2$-normalized penultimate embeddings—pulling same-class features together ($\text{cosine similarity} \to 1$) and pushing different subtypes orthogonal ($\text{cosine similarity} \to 0$):
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Asym-CE}} + \lambda \mathcal{L}_{\text{OPL}}$$

### Stage 5: Fast Uncertainty Quantification & Selective Deferral (`MC Dropout`)
- Extract early/mid-level backbone features **once** per image, then keep `nn.Dropout(p=0.3)` active (while keeping BatchNorm in `.eval()` mode) and run **$T = 20$ stochastic forward passes** through the **final block + classification head**. This preserves epistemic uncertainty while cutting inference latency by $>10\times$.
- Compute mean probability $\bar{p}_c = \frac{1}{T}\sum_{t=1}^T p_{t,c}$ and **Predictive Entropy**:
  $$H(y \mid x) = -\sum_{c=1}^{C} \bar{p}_c \log(\bar{p}_c)$$
- Evaluate **Expected Calibration Error (ECE)** (15 bins) and **Risk–Coverage Curves** across deferral rates (5%–15% most uncertain slides deferred to a hematologist).

### Stage 6: Visual Explainability (`Grad-CAM++`)
- Hook gradients on the final `DenseBlock` to produce 3-panel verification grids: **`Original Smear | HSV Nuclear Mask | Grad-CAM++ Heatmap`** for both confident predictions and deferred/misclassified cases.

---

## 4. Detailed Plan & Team Split

### Phase-by-Phase Execution Plan
| Phase | Tasks | Key Outputs |
| :--- | :--- | :--- |
| **Phase 1: Data Audit & Pipeline** | Run `audit_dataset.py`, build `folds_5.csv`, implement `stain_norm.py`, `hsv_mask.py`, and PyTorch `dataset.py`. | Clean 5-fold split CSV + verified 2-stream tensors ($448 \times 448$). |
| **Phase 2: Baseline Benchmarking** | Train `ResNet-50`, `DenseNet-121`, `EfficientNet-B0`, and vanilla `FSE-OPL-DenseNet` on the exact same 5 folds. | Baseline 5-fold Accuracy, Macro-F1, Precision, Recall, Confusion Matrices. |
| **Phase 3: Uncertainty & XAI** | Train `UA-FSE-OPL-DenseNet` (Asymmetric CE + OPL + MC Dropout $T=20$); compute ECE, Risk–Coverage curves, and Grad-CAM++ grids. | Acute FN drop table, Risk–Coverage plot, ECE score, 3-panel visual grids. |
| **Phase 4: Ablations & Stats** | Run ablations (w/o HSV branch, w/o FSE, w/o OPL, w/o Asymmetric CE) and two-tailed paired t-test ($p < 0.01$) across 5 folds. | Ablation table + statistical significance proof. |
| **Phase 5: Deliverables** | Update `Team01_ppt.pptx` (remove Venetoclax/mitochondria slides) and write IEEE/Elsevier manuscript. | Final PPT + Journal Paper. |

### Suggested 50/50 Team Split
- **Member 1 (Eyes — Data & Core Model):** `audit_dataset.py`, `stain_norm.py`, `hsv_mask.py`, `dataset.py`, `DenseNet-121` + `FSE` + `OPL` (`ua_fse_opl_densenet.py`), and baseline benchmarking (`ResNet-50`, `EfficientNet-B0`, `DenseNet-121`).
- **Member 2 (Safety Brake — Clinical Risk, Uncertainty & XAI):** `asymmetric_ce.py`, `mc_triage.py` ($T=20$ MC Dropout, Predictive Entropy, ECE, Risk–Coverage curves), `gradcam_pp.py` (3-panel grids), ablation runs, and paired t-tests (`stats.py`).

---

## 5. Implementation Blueprint

See [`IMPLEMENTATION.md`](IMPLEMENTATION.md) for the full directory layout (`configs/`, `src/data/`, `src/models/`, `src/losses/`, `src/eval/`).

- **Local Environment:** `Python 3.14.3`, `torch 2.14.0+cpu` (CPU-only locally).
  - Use **local CPU** for dataset auditing, preprocessing tests, HSV mask verification, and 1-batch smoke tests.
  - Use **Google Colab / Kaggle GPU (T4/P100/A100)** with mixed precision (`torch.cuda.amp`) for full 5-fold training across baselines and ablations.

---

## 6. Locked-In Design Decisions
- **Training Compute:** Google Colab / Kaggle GPU (`T4`/`P100`/`A100`) with mixed precision (`AMP`); local CPU for data audit & smoke tests.
- **Dual-Branch Fusion:** Dual-branch `DenseNet-121` (primary full-smear branch + lightweight/shared secondary HSV nuclear branch).
- **Uncertainty Inference:** Fast MC Dropout ($T=20$ passes on final block + classification head after single-pass early/mid feature extraction).

---

## 7. Research Gaps Addressed

See [`RESEARCH_GAPS.md`](RESEARCH_GAPS.md) for the full 5-paper matrix. In summary, we directly target:
1. **Acute Subtype Overlap (`ALL` vs. `AML`)** $\to$ HSV Nuclear Isolation + FSE + OPL.
2. **Reactive Lymphocyte Mimicry** $\to$ MC Dropout Predictive Entropy + Specialist Deferral.
3. **Symmetric Error Blindness** $\to$ Asymmetric Clinical-Risk Cost Matrix.
4. **Cross-Lab Stain Variability** $\to$ Macenko/Reinhard Stain Normalization.
5. **Unverified Black-Box Heatmaps** $\to$ Grad-CAM++ Visual Audits on both successes and failures.

---

## 8. Problems We Might Face & Mitigations

| Potential Problem | Why It Happens | Mitigation Strategy |
| :--- | :--- | :--- |
| **1. Partial Patient/Slide Metadata** | ~1,040 files are named `Image_*` without slide-ID prefixes, risking mild inter-fold similarity if split randomly. | Group all prefix-matched slides strictly into the same fold; stratify `Image_*` evenly and explicitly note this dataset limitation in Discussion. |
| **2. Class Imbalance** | `AML` has 747 images vs. `CML` (486) and `ALL` (492). | Use stratified 5-fold CV, report **Macro-F1** (not just accuracy), and combine class-balanced sampling with Asymmetric Clinical-Risk Loss. |
| **3. HSV Masking Failures on Pale/Over-Stained Slides** | Fixed HSV thresholds can miss faint nuclei or include stain debris. | Apply **Macenko/Reinhard stain normalization *before* HSV thresholding**, use $3 \times 3$ morphological opening/closing, and keep the full smear in Branch 1 as a safety net. |
| **4. Dual-Stream VRAM & Compute Overhead** | Two $448 \times 448$ streams + 5 folds $\times$ multiple baselines/ablations exceed local CPU capacity. | Develop/smoke-test locally on CPU; run full training with mixed precision (`torch.cuda.amp`) on Colab/Kaggle GPU; optionally share backbone weights or use lightweight fusion. |
| **5. $20\times$ Inference Latency from MC Dropout** | Running $T=20$ full forward passes per image slows down inference. | Extract backbone features **once** per image and run $T=20$ passes **only through the MC Dropout classification head** (or keep MC Dropout in the final block + head), cutting latency by $>10\times$. |
| **6. Over-Deferral or Poor Calibration** | Uncalibrated softmax or too-strict entropy threshold $\tau$ could defer 40%+ of slides. | Tune $\tau$ on validation folds via Risk–Coverage curves (targeting 5%–15% deferral) and verify calibration with 15-bin ECE. |
| **7. Single-Center Domain Shift** | The Zenodo dataset comes from one medical center (Sheikh Shakhbout Medical City). | Acknowledge single-center bias honestly in the paper's Limitations section; use stain normalization + geometric augmentations to maximize robustness. |
