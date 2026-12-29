# Does multi-omics profiling improve breast cancer prognosis estimates?

Exploratory comparison of clinical and molecular predictors across TCGA-BRCA, METABRIC and GSE20685. The latter is a transcriptomic cohort and cannot test a complete three-layer model on its own.

| METABRIC overall survival | C-index ↑ | Mean AUC at 1, 3 and 5 years ↑ | Integrated Brier score, years 1–5 ↓ |
|---|---:|---:|---:|
| Clinical | 0.6374 | 0.5729 | 0.3329 |
| Clinical plus three molecular layers | 0.6318 | 0.6329 | 0.3181 |

The combined model had lower average prediction error and higher mean time-specific AUC. Its overall C-index was slightly lower. These measures answer different questions. The table alone does not establish superiority or clinical benefit.

Source: results/v3_tripod_gold/Table_TRIPOD_Calibration_and_Dropout.csv. Values transcribed from stored outputs. Check the raw cohort mapping and repeat both models on identical patients before drawing endpoint-specific conclusions. Keep disease-specific survival separate. The endpoint guard rejects missing or unfamiliar cause-of-death labels pending codebook review. Verify that recorded follow-up is appropriate for the target endpoint. Report both models and paired uncertainty for each endpoint.

## Repository Structure & Figures

* `Fig1_MultiCohort_Benchmark.png` — Multi-cohort cross-platform C-index and $1\text{--}5$ year dynamic ROC-AUC benchmark.
* `Fig2_KaplanMeier_AllCohorts.png` — Kaplan--Meier survival stratification across TCGA-Train, TCGA-Test, METABRIC, and GEO GSE20685.
* `Fig3_Multivariable_Cox_Forest.png` — Multivariable Cox proportional hazards forest plot in external METABRIC ($n = 1,865$).
* `Fig4_SHAP_Interpretability.png` — Permutation SHAP feature attribution across the multi-omics signature in METABRIC.
* `Fig5_Immune_and_Therapeutic_Vulnerability.png` — MSigDB Hallmark pathway enrichment across high-risk vs. low-risk METABRIC strata.
* `Fig6_Decision_Curve_Analysis.png` — $5$-year Decision Curve Analysis (`DCA`) in METABRIC ($n = 1,808$).
* `Fig7_Calibration_and_ModalityDropout.png` — $5$-year decile survival calibration and missing-modality DNA dropout evaluation.
* `Fig8_TIME_Immune_Checkpoints.png` — Tumor Immune Microenvironment (`TIME`) cell-state and checkpoint profiles in METABRIC.

---

## Data Sources & Reproducibility

All primary datasets are publicly available through:
* **cBioPortal:** `brca_tcga_pan_can_atlas_2018` and `brca_metabric`
* **NCBI GEO:** `GSE20685`

---

## Citation

Muhammad Nadeem (2026). *Breast cancer prognosis across cohorts*. [Research software](https://github.com/Nadeem786087/BRCA-MultiOmics-Prognosis). See CITATION.cff for attribution. Treat manuscript drafts and older figure captions as exploratory pending endpoint review.
