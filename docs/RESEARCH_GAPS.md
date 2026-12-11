# Research Gaps & Literature Positioning (Jan 2024 – 2026)

## 1. Literature Synthesis (Aligned with `LIT-REVIEW.pdf` & `PROJECT_PLAN.md`)

| # | Study & Venue | Core Methodology | Key Strengths | Demerits / Unresolved Gaps |
| :-: | :--- | :--- | :--- | :--- |
| **01** | **Syed et al.** (*JMAI*, 2025, `10.21037/jmai-24-74`) — *Base Paper* | Hierarchical `DenseNet-121` (binary Leukemia vs. Normal $\to$ 3-class & 5-class) on 7,255 HPF smears. | Real-world clinical HPF dataset; patient-level splits; 92% accuracy on 3-class. | **5-class accuracy drops to 70%** (`ALL F1 = 0.36`, `AML F1 = 0.57`); no cell segmentation; symmetric loss; deterministic-only (reactive ambiguity = Limitation #1); qualitative Grad-CAM on 3 images. |
| **02** | **Takala et al.** (*MDPI Applied Sciences*, Jul 2026, Vol. 16, 6774) — *LeukSNN* | Spiking Neural Network with SADS Conv & Spike Activity Mapping; benchmarks `FSE-OPL-DenseNet` (Zhang & Xue, 2025) on ALL-IDB1/2 & ALLID. | Validates `FSE-OPL-DenseNet` (97.07%–99.00%) as a strong neuro-fuzzy SOTA baseline. | Evaluated **only on ALL** (binary / 4-stage) without `AML`/`CML`/`CLL`/`Normal & Reactive` classes, patient-level metadata, or uncertainty calibration. |
| **03** | **Altalhi & Alzahrani** (*MDPI Diagnostics*, Jan 2026, `PMC12840192`) | Transfer learning across 7 CNNs with MixUp/AugMix and dual XAI (Grad-CAM + LIME) on 66,550 images. | Proves `DenseNet-121` yields the most consistent, nucleus-centric Grad-CAM/LIME maps. | Merged public datasets without patient-level splits or a `Normal & Reactive` mimicry class; lacks stain normalization, fuzzy attention, and uncertainty quantification. |
| **04** | **Amir Afsar & Navamani** (*Frontiers in Digital Health*, Aug 2026, `10.3389/fdgth.2026.1874695`) | Scoping review of 59 studies (2023–2026) across imaging, genomics, flow cytometry, and multimodal fusion. | Up-to-date synthesis of clinical translation bottlenecks. | Identifies **four systemic deployment gaps**: cross-lab stain variability, class imbalance, lack of explainability, and lack of uncertainty calibration. |
| **05** | **Mehmood et al.** (*Frontiers in Medicine*, Oct 2026, `10.3389/fmed.2026.1959061`) — *UGDE* | 3-CNN ensemble (`MobileNetV3-Large`, `EfficientNet-B0`, `ShuffleNetV2`) + **MC Dropout ($T=20$)** + Temperature Scaling + Split Conformal Prediction + Quantitative Grad-CAM on 16,027 single-cell images (78 patients). | Demonstrates ECE calibration (2.3% $\to$ 0.8%), Risk–Coverage curves, and quantitative Grad-CAM (75% nuclear attention on lymphoblasts, failure taxonomy). | **Single-cell cropped images only** (not HPF smears; no nuclear segmentation front-end); **no CLL/CML or `Normal & Reactive` differential**; symmetric CE loss without acute FN penalty; $3\times 20 = 60$ pass ensemble overhead. |

*(Supporting 2025 context: Zhang & Xue, 2025 introduced `FSE-OPL-DenseNet`; Nasralla et al., PLOS ONE 2025 demonstrated the need for nuclear semantic segmentation from complex smear backgrounds.)*

---

## 2. Five Concrete Research Gaps Targeted by `UA-FSE-OPL-DenseNet`
1. **Acute Subtype Overlap (`ALL` vs. `AML`):** Standard CNNs on raw HPFs fail to separate acute blasts (`ALL F1 = 0.36`, `AML F1 = 0.57` in Syed et al., 2025). We address this via **HSV nuclear isolation + FSE attention + Orthogonal Projection Loss (OPL)**.
2. **Reactive Lymphocyte Mimicry:** Severe infections mimic leukemic blasts in `Normal & Reactive` smears, and deterministic models force risky guesses. We address this via **MC Dropout predictive entropy ($T=20$)** and deferral thresholds ($\tau$).
3. **Symmetric Error Blindness:** Standard cross-entropy treats an acute leukemia miss (`AML`/APL or `ALL` $\to$ `Normal & Reactive`) the same as minor chronic errors. We address this via **Asymmetric Clinical-Risk Loss**.
4. **Stain & Format Variability:** Cross-lab dye differences and mixed `.jpg`/`.png` formats in real-world releases can introduce shortcut bias. We address this via **Macenko/Reinhard stain normalization** and uniform RGB tensor decoding.
5. **Unverified Black-Box Explanations:** Most studies show only a few cherry-picked Grad-CAM samples. We address this via **Grad-CAM++ visual auditing** across both confident predictions and deferred/misclassified cases.
