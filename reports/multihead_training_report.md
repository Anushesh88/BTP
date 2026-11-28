# Phase 7: Multi-Head Classifier Training & Evaluation Report

> **Architecture**: Standardized Multi-Task Neural Trunk on 1632-dim Dual-Branch Fused Features (Deep Global + Region Crops + Handcrafted Descriptors) with Balanced Class Weighting.

## Performance Comparison: Phase 3 Baseline vs. Phase 7 Multi-Head Fused

| Target Head | Majority Macro F1 | Phase 3 Baseline Macro F1 | Phase 7 Fused Macro F1 | Majority Acc | Phase 3 Baseline Acc | Phase 7 Fused Acc |
| --- | --- | --- | --- | --- | --- | --- |
| Raga | 0.236 | 0.547 | 0.330 | 89.4% | 92.9% | 84.7% |
| School | 0.475 | 0.837 | 0.742 | 90.6% | 94.1% | 87.1% |
| Period | 0.133 | 0.369 | 0.344 | 50.0% | 60.9% | 56.5% |

## Reading these numbers
- *Majority* always predicts the most common training label. About 90% of test paintings are Mughal and Non-Ragamala, so accuracy mostly measures the majority class; compare **macro F1 against the majority floor**.
- One 85-painting test split cannot rank the baseline and the fused model reliably. Confidence intervals and grouped cross-validation are in [`final_evaluation_report.md`](final_evaluation_report.md) and [`grouped_cv_report.md`](grouped_cv_report.md).
- There is no artist head (too few attributed paintings). The school head decides Mughal vs Rajasthani only; "none of them" comes from the miniature gate in `predict.py`.
- **Saved Model Checkpoint**: [`models/multihead_fused_classifier.pt`](../models/multihead_fused_classifier.pt)

## Confusion Matrices (Fused Features)
- Raga: [`multihead_confusion_matrix_raga.png`](multihead_confusion_matrix_raga.png)
- School: [`multihead_confusion_matrix_school.png`](multihead_confusion_matrix_school.png)
- Period: [`multihead_confusion_matrix_period.png`](multihead_confusion_matrix_period.png)
