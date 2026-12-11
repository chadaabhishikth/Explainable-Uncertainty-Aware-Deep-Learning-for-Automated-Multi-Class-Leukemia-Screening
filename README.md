# Explainable, Uncertainty-Aware Deep Learning for Automated Multi-Class Leukemia Screening

Explainable, uncertainty-aware neuro-fuzzy DenseNet (`UA-FSE-OPL-DenseNet`, PyTorch) for **5-class** leukemia screening on high-power field (HPF) peripheral blood smears—featuring stain normalization, RGB-to-HSV nuclear isolation, Fuzzy Squeeze-and-Excitation (FSE) blocks, Asymmetric Clinical-Risk + Orthogonal Projection Loss (OPL), Monte Carlo (MC) Dropout triage, and Grad-CAM++ visual auditing.

## Dataset
* **Zenodo DOI:** `10.5281/zenodo.17814776` (Associated Paper: Syed et al., *JMAI* 2025, `10.21037/jmai-24-74`)
* **Total Images:** 2,832 Wright–Giemsa–stained HPF images across **5 diagnostic categories**:
  * `Acute Myeloid Leukemia` (747, includes APL)
  * `Normal & Reactive` (574)
  * `Chronic Lymphocytic Leukemia` (533)
  * `Acute Lymphoblastic Leukemia` (492)
  * `Chronic Myeloid Leukemia` (486)

## Documentation
* [Project Plan & Technical Guide](PROJECT_PLAN.md)
* [Methodology](docs/METHODOLOGY.md) — 5-stage pipeline, mathematical formulations, and evaluation protocol
* [Novelty](docs/NOVELTY.md) — Direct mapping from Syed et al. (2025) gaps to `UA-FSE-OPL-DenseNet`
* [Research Gaps](docs/RESEARCH_GAPS.md) — Literature synthesis (Jan 2024–2026) and clinical/technical gaps
* [Implementation Blueprint](docs/IMPLEMENTATION.md) — Repository layout, module specs, hyperparameters, and dataset audit findings
