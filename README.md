# Breast cancer survival across TCGA and METABRIC

**Question.** Can a compact molecular panel improve overall survival estimates beyond age when transferred between platforms?

The December 2026 rerun used 1,037 TCGA-BRCA patients with 147 deaths for development and 1,903 METABRIC patients with 1,103 deaths for evaluation. The comparison uses the same patients and overall survival endpoint in both models.

| METABRIC | Age alone | Age + molecular panel |
|---|---:|---:|
| C-index | 0.5893 | 0.5950 |
| AUC at 12 months | 0.5781 | 0.6406 |
| AUC at 36 months | 0.5182 | 0.5650 |
| AUC at 60 months | 0.5396 | 0.5755 |
| Integrated Brier score, months 12–60 | 0.09993 | 0.09980 |

**Conclusion.** The C-index difference was +0.0058 (paired bootstrap 95% interval −0.0086 to +0.0199). The overall improvement is uncertain. The higher 12-month AUC is exploratory. Age alone is a limited comparator. This study cannot establish benefit beyond a complete clinical model.

## Reproducible design

- Public data sources include [TCGA PanCancer Atlas](https://www.cbioportal.org/study/summary?id=brca_tcga_pan_can_atlas_2018) and [METABRIC](https://www.cbioportal.org/study/summary?id=brca_metabric). Use one primary sample per sequenced patient, sorted by sample ID. Require positive survival time and age, known event status, expression and copy number across the panel. Cases without a reported mutation are retained when sequenced. No recorded call may also reflect assay coverage.
- The fixed exploratory panel in [fetch_panel.py](fetch_panel.py) uses expression ranks within each sample and discrete copy number for 12 genes. Mutation indicators cover 10 genes. CCND1 and MYC were omitted from the mutation block because the METABRIC query returned no calls. Platform effects remain possible.
- Age at diagnosis is the shared clinical input. Tumour stage and Nottingham Prognostic Index are not interchanged. A single ridge Cox model avoids combining fitted risks from the training patients. Five-fold TCGA tuning fits preprocessing separately within each fold. No outcome-driven gene screening is used. METABRIC informed earlier work and assay checks, so this is exploratory transfer rather than untouched validation.
- Concordance uses all follow-up. For time-dependent AUC and prediction error, follow-up beyond month 61 is administratively censored at 61. No patients are removed for surviving past that point. Censoring weights are estimated in the evaluation cohort. The percentile interval uses 1,000 paired patient resamples and fixed fitted models.

## Reproduce with Python 3.12

```sh
python -m pip install -r requirements-panel.txt
python fetch_panel.py
python evaluate_panel.py
```

[Aggregate results and input checksums](panel_results.json) include selected penalties and fold averages used for tuning. Keep the raw/ cache local. Public data may change. Follow the source studies’ terms.

## Version history

The earlier TCGA, METABRIC and GSE20685 experiments in src/, results/ and manuscript/ use different cohorts and endpoints. They are archived experiments. Use the root scripts above for the numbers on this page. No disease-specific survival, clinical utility, publication or reporting-compliance claim is made for this analysis.

Muhammad Nadeem • Research software, 2026 • [Citation](CITATION.cff) • [Licence](LICENSE). Analysis code and documentation revised with AI assistance.
