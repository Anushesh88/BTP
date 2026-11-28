# Phase 7 Multi-Head Fused Benchmark Report

> **Architecture**: Frozen ViT/CLIP visual embeddings + Regularized Logistic Regression.
> **Purpose**: Benchmark floor that all subsequent multi-modal and fine-tuned models must beat.

## Summary Metrics

| Target Head | Accuracy | Macro F1 | Weighted F1 | ECE | Num Classes | Support |
| --- | --- | --- | --- | --- | --- | --- |
| Raga | 84.71% | 0.3297 | 0.8610 | 0.0567 | 4 | 85 |
| School | 87.06% | 0.7421 | 0.8899 | 0.1120 | 2 | 85 |
| Period | 56.52% | 0.3444 | 0.5957 | 0.1121 | 6 | 46 |

## Comparison with Target Goal (85% - 90%)

- **Target Performance**: 85.00% – 90.00% across critical heads (Raga, School, Period).
- **Baseline Assessment**: Baseline provides the uncalibrated linear boundary on pre-trained visual representations.
- **Confusion Note**: Raga classes exhibit visual overlap; confusion matrices have been generated for error diagnosis.

## Confusion Matrix Artifacts

- **Raga**: [`multihead_confusion_matrix_raga.png`](multihead_confusion_matrix_raga.png)
- **School**: [`multihead_confusion_matrix_school.png`](multihead_confusion_matrix_school.png)
- **Period**: [`multihead_confusion_matrix_period.png`](multihead_confusion_matrix_period.png)
