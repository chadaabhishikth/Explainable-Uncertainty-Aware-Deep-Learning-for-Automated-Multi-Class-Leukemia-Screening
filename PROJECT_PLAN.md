# Project Plan & Complete Technical Guide: `UA-FSE-OPL-DenseNet`

**Proposed Journal Title:** *Uncertainty-Aware and Explainable Neuro-Fuzzy DenseNet for Automated Acute Leukemia Classification on High-Power Peripheral Blood Smears*

---

## 1. Executive Summary & Project Pivot

### What We Are Building
We are building an **automated, uncertainty-aware, explainable computer-vision triage system** (`UA-FSE-OPL-DenseNet`) that classifies high-power field (HPF) peripheral blood smear (PBS) microscopy images into **5 diagnostic categories** (matching the Dec 2025 Zenodo release):
1. **Acute Myeloid Leukemia (AML)** *(747 images; includes APL/APML)*
2. **Acute Lymphoblastic Leukemia (ALL)** *(492 images)*
3. **Chronic Lymphocytic Leukemia (CLL)** *(533 images)*
4. **Chronic Myeloid Leukemia (CML)** *(486 images)*
5. **Normal & Reactive** *(574 images; combines healthy smears and non-malignant reactive lymphocytosis)*

### Why We Pivoted
Our earlier draft (`Team01_ppt.pptx`) mixed peripheral blood smear deep learning with wet-lab AML molecular biology (Venetoclax, BCL-2, mitochondrial apoptosis, ROCK inhibitors). To meet **peer-reviewed journal standards**, this plan unifies the entire project into a cohesive **Computer Vision + Neuro-Fuzzy + Explainable AI (XAI) + Uncertainty Quantification** pipeline, backed strictly by **Jan 2024–2026 literature** and a **December 2025 benchmark dataset**.

---

## 2. Clinical Motivation & Healthcare Cost Framing

### Three Problems in Current Leukemia Screening
1. **Human Subjectivity:** Manual microscopic examination suffers from visual fatigue and high inter-observer variability.
2. **The "Reactive" Mimicry Trap:** Severe viral or bacterial infections produce *reactive lymphocytes* that closely resemble leukemic blasts, triggering false alarms and expensive downstream referrals.
3. **Black-Box AI Overconfidence:** Standard CNNs cannot explain *why* they predicted a class and silently output high-confidence wrong predictions on ambiguous slides.

### Cost Impact in India (Journal-Safe Framing)
* **Routine CBC / Peripheral Blood Smear:** ₹150 – ₹1,500
* **Confirmatory Flow Cytometry:** ₹7,490 – ₹18,900
* **Molecular / PCR Panels:** ₹7,900 – ₹30,000+

> **What we DO NOT claim:** A blood smear AI cannot detect cell-surface protein markers (`CD19`, `CD33`, `CD34`) or DNA mutations (`BCR-ABL`, `FLT3`). Therefore, it **does not replace** Flow Cytometry or PCR for confirmed leukemia patients.

> **Where we ACTUALLY cut costs (Zero-Hardware Triage Gatekeeper):**
> 1. **Filters False Alarms:** Accurately separates `Normal & Reactive` smears from malignancies so healthy/infected patients are not pushed into unnecessary ₹10,000+ Flow Cytometry panels.
> 2. **Narrows Confirmatory Testing:** By separating the 5 diagnostic categories (`AML`, `ALL`, `CLL`, `CML`, `Normal & Reactive`) with visual proof, pathologists can order targeted confirmatory panels immediately instead of broad, expensive screens.
> 3. **Safe Human-in-the-Loop Triage:** High-confidence slides are fast-tracked, while high-uncertainty slides are automatically flagged for a specialist hematologist.

---

## 3. Dataset Specification

* **Dataset Name:** *High-Power Field Peripheral Blood Smear Images for Leukemia Classification (AML, ALL, CLL, CML, Reactive, Normal)*
* **Source:** Zenodo / Indexed in the NIH National Library of Medicine (NLM) Dataset Catalog
* **DOI:** `10.5281/zenodo.17814776` (Associated Paper: `10.21037/jmai-24-74`)
* **Release Date:** December 2025
* **Size & Modality:** **2,832** Wright–Giemsa–stained high-power field (HPF) peripheral blood smear microscopy images across **5 classes** (`AML`: 747, `Normal & Reactive`: 574, `CLL`: 533, `ALL`: 492, `CML`: 486).
* **Data Audit Notes:** ~63% of filenames carry slide/specimen ID prefixes (7–11 unique prefixes per class, with 3 prefixes shared between a leukemia class and `Normal & Reactive`), while 1,040 files (~37%, including 516/574 in `Normal & Reactive`) are named `Image_*` without slide IDs, and formats mix `.jpg` and `.png`. All images are decoded to raw RGB tensors and standardized to $448\times448$ before training.

---

## 4. Main Base Paper & Literature Foundation (Jan 2024 – 2026)

| Role | Paper | Journal & Year | Why It Is Essential |
| :--- | :--- | :--- | :--- |
| **Main Base Paper** | *Novel hierarchical deep learning models predict type of leukemia from whole slide microscopic images of peripheral blood* (Syed et al.) | *J. Med. Artif. Intell. (JMAI)*, 2025 (`10.21037/jmai-24-74`) | Official paper behind our Dec 2025 Zenodo dataset. Their `DenseNet-121` baseline hits 92% on 3-class, but drops to **70% accuracy (77% F1)** on 5-class—explicitly calling for better `ALL` vs. `AML` separation, nuclear segmentation, and human-in-the-loop AI. |
| **Architecture Benchmark** | *LeukSNN: A Novel Spiking Neural Network for Efficient Acute Lymphoblastic Leukemia Diagnosis* (Takala et al.) | *MDPI Applied Sciences*, Jul 2026 (Vol. 16, 6774) | Directly benchmarks **`FSE-OPL-DenseNet`** (Zhang & Xue, 2025) as a strong SOTA neuro-fuzzy baseline alongside lightweight architectures. |
| **XAI Justification** | *Demystifying Deep Learning Decisions in Leukemia Diagnostics Using Explainable AI* (Altalhi & Alzahrani) | *MDPI Diagnostics*, Jan 2026 (`PMC12840192`) | Evaluates CNNs + **Grad-CAM / LIME** on 66,550 images; confirms `DenseNet-121` produces the most consistent, nucleus-centric visual explanations. |
| **Low-Cost Deployment** | *A Lightweight Explainable Deep Learning for Blood Cell Classification* (Nguyen et al.) | *CMES*, Nov 2025 (`10.32604/cmes.2025.070419`) | Supports low-cost, explainable peripheral blood smear screening (`GRsNet` + Grad-CAM/LIME/SHAP) for resource-constrained clinics. |
| **2026 Domain Survey** | *Recent advances in deep learning for leukemia diagnosis* (Amir Afsar & Navamani) | *Frontiers in Digital Health*, Aug 2026 (`10.3389/fdgth.2026.1874695`) | Frames 2026 SOTA trends and open clinical gaps: stain variability, class imbalance, lack of explainability, and lack of uncertainty calibration. |
| **Uncertainty & Calibration Benchmark** | *High performance white blood cell classification using ensemble CNNs with Monte Carlo dropout and conformal prediction* (Mehmood et al.) | *Frontiers in Medicine*, Oct 2026 (`10.3389/fmed.2026.1959061`) | Validates MC Dropout ($T=20$), ECE, Risk–Coverage curves, and quantitative Grad-CAM on single-cell WBCs—while leaving HPF smears, `CLL`/`CML`/`Normal & Reactive`, and asymmetric clinical-risk loss unsolved. |

---

## 5. End-to-End Technical Architecture (`UA-FSE-OPL-DenseNet`)

```text
[Raw HPF Blood Smear]
         │
         ├──► 1. Stain Normalization (Macenko / Reinhard)
         │          │
         │          ├──► Full Normalized Smear ──────────────────┐
         │          │                                            ▼
         │          └──► 2. RGB-to-HSV Nuclear Isolation ──► [Dual-Input DenseNet-121 Backbone]
         │                                                       │
         │                                                       ▼
         │                                           3. Fuzzy Squeeze-and-Excitation (FSE)
         │                                              (Gaussian membership in [0, 1])
         │                                                       │
         │                                                       ▼
         │                                           4. Latent Feature Space + Asymmetric Risk & OPL
         │                                              (L_total = L_Asym-CE + λ * L_OPL)
         │                                                       │
         │                                                       ▼
         │                                           5. MC Dropout Head (T = 20 passes)
         │                                              ├── Mean Probability (p̄_c)
         │                                              └── Predictive Entropy H(y|x)
         │                                                       │
         │                                    ┌──────────────────┴──────────────────┐
         │                                    ▼                                     ▼
         │                         [Low Entropy: Confident]             [High Entropy: Ambiguous]
         │                         Fast-Track Prediction                Flag for Hematologist
         │                                    │                                     │
         │                                    └──────────────────┬──────────────────┘
         │                                                       ▼
         └──► 6. Grad-CAM++ Visual Verification ──► [Original | HSV Mask | Heatmap Grid]
```

### Component Breakdown
1. **Stain Normalization & RGB-to-HSV Nuclear Isolation:**
   - *Macenko/Reinhard normalization* removes hospital-to-hospital dye/lighting bias so the model learns cell morphology instead of stain color.
   - *RGB-to-HSV thresholding* isolates dark purple nuclei against a black background. Feeding both the full smear and isolated nucleus forces attention onto nuclear morphology.
2. **`DenseNet-121` Backbone:**
   - Dense connections preserve both fine-grained chromatin texture (early layers) and nuclear-to-cytoplasmic shape (deep layers) with fewer parameters than ResNets.
3. **Fuzzy Squeeze-and-Excitation (FSE) Attention Blocks:**
   - Uses Gaussian/bell-shaped membership functions in $[0, 1]$ instead of crisp thresholds to handle blurry, ambiguous boundaries between nucleus, cytoplasm, and background.
4. **Asymmetric Clinical-Risk Loss & Orthogonal Projection Loss (OPL):**
   - *Asymmetric Cost-Sensitive Cross-Entropy* ($\mathcal{L}_{\text{Asym-CE}}$) applies a clinical penalty matrix that heavily penalizes acute leukemia (AML/ALL) false negatives—especially misclassifying AML (which includes emergency APL) or ALL as `Normal & Reactive`.
   - *Orthogonal Projection Loss (OPL)* enforces geometric separation in latent space: same-class embeddings cluster tightly ($\text{cosine similarity} \to 1$) while different subtypes (especially ALL vs. AML) are pushed orthogonal ($\text{cosine similarity} \to 0$):
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Asym-CE}} + \lambda \mathcal{L}_{\text{OPL}}$$
5. **Uncertainty Quantification via Monte Carlo (MC) Dropout:**
   - Keeps Dropout active during inference and runs $T = 20$ stochastic forward passes per image.
   - Computes **Predictive Entropy**:
     $$H(y \mid x) = -\sum_{c=1}^{C} \bar{p}_c \log(\bar{p}_c)$$
   - Evaluates calibration via **Expected Calibration Error (ECE)** and **Risk–Coverage Curves** (measuring diagnostic accuracy when deferring the top 5%–15% most uncertain slides).
6. **Explainable AI (Grad-CAM++):**
   - Computes positive partial derivatives of the target class score w.r.t. the final dense block feature maps to verify focus on blast nuclei and chromatin rather than background artifacts.

---

## 6. Step-by-Step Execution Plan

### Phase 1: Data Audit & Preprocessing
- [x] Download and inspect the Dec 2025 Zenodo dataset (`10.5281/zenodo.17814776`) for class counts, filename prefixes, and file extensions.
- [ ] Create a **leak-free 5-fold cross-validation split** (hybrid grouped+stratified split: keep slide-ID groups intact across folds and stratify `Image_*` files across the 5 folds).
- [ ] Implement the PyTorch `Dataset` pipeline with stain normalization, RGB-to-HSV nuclear masking, and geometric augmentations (rotations, flips—avoiding heavy color jitter that distorts staining).

### Phase 2: Baseline Benchmarking
Train and evaluate 4 baselines on the exact same 5-fold splits:
- [ ] `ResNet-50`
- [ ] `DenseNet-121`
- [ ] `EfficientNet-B0`
- [ ] Vanilla `FSE-OPL-DenseNet` (primary architectural baseline)

### Phase 3: Proposed Upgrade (`UA-FSE-OPL-DenseNet`)
- [ ] Inject MC Dropout layers before the classification head of `FSE-OPL-DenseNet`.
- [ ] Implement the $T = 20$ stochastic inference loop to compute mean predictions, predictive entropy, and Expected Calibration Error (ECE).
- [ ] Generate **Risk–Coverage Curves** showing accuracy gains when deferring the top 5%–15% most uncertain slides to a hematologist.
- [ ] Integrate **Grad-CAM++** to produce side-by-side verification grids (`Original Smear | HSV Nuclear Mask | Grad-CAM++ Heatmap`) for both correct predictions and failure cases.

### Phase 4: Ablation Study & Statistical Proof
- [ ] Build the Ablation Table comparing:
  - Full Model (`UA-FSE-OPL-DenseNet`)
  - Without HSV Nuclear Branch
  - Without Fuzzy SE (FSE) Blocks
  - Without Orthogonal Projection Loss (OPL)
- [ ] Run a **two-tailed paired t-test ($p < 0.01$)** across the 5 folds against the baselines to prove statistical significance.

### Phase 5: Deliverables
- [ ] **Updated Presentation (`Team01_ppt.pptx`):** Remove all AML drug/Venetoclax/mitochondria slides; insert the unified CV + XAI + Uncertainty framework and the 5 Jan 2024–2026 Literature Review papers.
- [ ] **Journal Manuscript (IEEE / Elsevier Format):**
  - Abstract (Structured, 200–250 words)
  - Introduction (Clinical motivation, cost-triage framing, explicit contributions)
  - Related Work (Strictly Jan 2024–2026 peer-reviewed papers)
  - Materials and Methods (Dataset, preprocessing, math formulations, hyperparameters)
  - Results & Ablation Study (Metrics tables, confusion matrix, ROC-AUC, Risk–Coverage curve, Grad-CAM++ grid)
  - Discussion & Limitations (Honest analysis of failure cases, single-center bias, partial slide-ID metadata, inference latency)
  - Conclusion

---

## 7. Detailed Documentation Index
- [Novelty & Base-Paper Alignment](docs/NOVELTY.md)
- [Research Gaps & Literature Positioning](docs/RESEARCH_GAPS.md)
- [End-to-End Methodology](docs/METHODOLOGY.md)
- [Implementation Blueprint](docs/IMPLEMENTATION.md)
