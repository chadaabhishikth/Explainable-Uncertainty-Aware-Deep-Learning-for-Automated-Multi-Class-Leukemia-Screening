# Novelty & Direct Alignment with Base Paper (`jmai-08-5.pdf`)

## 1. Relationship Between the 2025 Paper and the Dec 2025 Dataset
* **Same Lead Author & Clinical Center:** Naveed Syed, Sheikh Shakhbout Medical City (Abu Dhabi).
* **Base Paper (*JMAI*, 2025, `10.21037/jmai-24-74`):** Evaluated hierarchical `DenseNet-121` on 7,255 private HPF images (3-class accuracy 92%, but **5-class accuracy dropped to 70%**).
* **Public Benchmark (Zenodo, Dec 2025, `10.5281/zenodo.17814776`):** Curated, de-identified subset of **2,832 HPF images** across the **5 diagnostic categories** (`AML` [incl. APL], `ALL`, `CLL`, `CML`, `Normal & Reactive`), explicitly linked to `10.21037/jmai-24-74` as its Associated Publication.

---

## 2. Four Exact Gaps in Syed et al. (2025) Solved by This Project

| What Syed et al. (2025) Did | Admitted Limitation / Failure | Our Novel Contribution (`UA-FSE-OPL-DenseNet`) |
| :--- | :--- | :--- |
| **1. Vanilla `DenseNet-121` on raw $448\times448$ HPF images** | 5-class accuracy dropped to **70%** (**ALL F1 = 0.36**, **AML F1 = 0.57**). Conclusions & Appendix 5 explicitly state **cell segmentation** is needed to separate ALL from AML. | **HSV Nuclear Isolation + FSE-OPL-DenseNet:** Isolates stained leukocyte nuclei in HSV space, applies **Fuzzy Squeeze-and-Excitation (FSE)** for irregular blast borders, and uses **Orthogonal Projection Loss (OPL)** to push ALL and AML clusters apart in latent space. |
| **2. Standard Categorical Cross-Entropy** | Treats all misclassifications equally—missing an acute leukemia (`AML`/APL or `ALL`) as `Normal & Reactive` is penalized the same as a minor chronic/reactive mix-up. | **Asymmetric Clinical-Risk Loss:** Applies a cost-sensitive penalty matrix that heavily punishes acute leukemia false negatives, directly reducing silent high-risk misses. |
| **3. Deterministic Predictions Only** | Highlight Box explicitly calls for **human-in-the-loop AI designs**, and Table S3 lists **reactive cell ambiguity** as Limitation #1. | **MC Dropout Uncertainty Triage:** Runs $T=20$ stochastic forward passes, computes predictive entropy $H(y\mid x)$, and defers ambiguous/reactive-borderline smears to a hematologist (evaluated via **ECE** and **Risk–Coverage curves**). |
| **4. Qualitative-Only Grad-CAM (3 sample images)** | No sharper nuclear localization or systematic auditing of failure/ambiguous cases. | **Grad-CAM++ Visual Auditing:** Generates side-by-side *(Original Smear \| HSV Nuclear Mask \| Grad-CAM++ Heatmap)* grids across both confident predictions and deferred/misclassified cases. |

---

## 3. Clinical & Cost-Triage Positioning (Journal-Safe Framing)
* **What we do NOT claim:** Blood smear computer vision cannot detect cell-surface immunophenotypes (`CD19`, `CD33`, `CD34`) or genetic mutations (`BCR-ABL`, `FLT3`). It **does not replace** Flow Cytometry (₹7,490–₹18,900) or Molecular/PCR panels (₹7,900–₹30,000+).
* **Where the system adds clinical value:** It acts as a **zero-hardware-cost triage gatekeeper** at the ₹150–₹1,500 peripheral smear stage—filtering out `Normal & Reactive` false alarms, narrowing confirmatory panel selection across the 5 categories, and escalating high-uncertainty slides to a specialist hematologist.
