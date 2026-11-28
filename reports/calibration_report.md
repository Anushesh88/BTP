# Phase 8: Model Calibration & Uncertainty Estimation Report

> **Objective**: Optimize post-hoc temperature scaling ($T > 0$) on the validation set using Negative Log-Likelihood (NLL) so that a confidence of '70%' empirically corresponds to ~70% true precision.

## Calibration Performance Summary (Held-Out Test Split)

| Target Head | Optimal Temp (T) | ECE Before | ECE After (Calibrated) | ECE Improvement | Brier Score Pre | Brier Score Post |
| --- | --- | --- | --- | --- | --- | --- |
| Raga | 1.048 | 5.67% | 5.72% | +0.04% | 0.1958 | 0.1946 |
| School | 1.643 | 11.20% | 8.36% | 2.85% | 0.2075 | 0.1847 |
| Period | 1.260 | 11.21% | 14.75% | +3.54% | 0.5887 | 0.5825 |

## Domain & Methodological Insights
- **Empirical Alignment**: Temperature scaling softens overconfident logits without changing top-1 class rankings (argmax is invariant).
- **Validation Splitting**: Temperatures were strictly learned on the held-out validation set to eliminate data leakage.
- **Learned Scalers Saved**: [`models/temperature_scalers.json`](../models/temperature_scalers.json)

## Reliability Diagrams (Pre vs. Post Scaling)
- Visual reliability curves and confidence calibration bins: [`reliability_diagrams.png`](reliability_diagrams.png)
