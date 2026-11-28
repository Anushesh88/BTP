# Grouped Cross-Validation (train + val)

> 477 paintings in 138 album groups, 5 folds; whole albums are held out in each fold, stratified by school × Ragamala. Early stopping uses an inner album-level split of the training folds. Artist is not evaluated (too few attributed paintings).

Fold sizes are uneven because two groups are very large (Tuti-nama, 160 folios; detail studies, 116 crops), and per-fold macro F1 is noisy when a fold holds only a handful of minority-class paintings. The pooled out-of-fold scores are therefore the headline numbers.

## Macro F1 per fold (mean ± std over folds)

| Head | Majority | Baseline | Final |
| --- | --- | --- | --- |
| Raga | 0.345 ± 0.071 | 0.429 ± 0.071 | 0.521 ± 0.128 |
| School | 0.474 ± 0.019 | 0.790 ± 0.096 | 0.774 ± 0.146 |
| Period | 0.061 ± 0.057 | 0.200 ± 0.103 | 0.218 ± 0.125 |

## Pooled out-of-fold predictions, with 95% album-level bootstrap intervals

| Head | N | Majority macro F1 | Baseline macro F1 | Final macro F1 | Final balanced acc | Final vs majority | Final vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raga | 477 | 0.239 [0.217, 0.327] | 0.340 [0.297, 0.516] | 0.365 [0.303, 0.565] | 43.7% [40.5, 61.8] | better | not distinguishable |
| School | 476 | 0.479 [0.432, 0.493] | 0.776 [0.620, 0.911] | 0.743 [0.592, 0.895] | 88.9% [83.2, 95.5] | better | not distinguishable |
| Period | 377 | 0.030 [0.013, 0.117] | 0.229 [0.115, 0.298] | 0.238 [0.144, 0.345] | 31.6% [24.9, 43.2] | better | not distinguishable |

"Better"/"worse" means the 95% interval of the paired macro-F1 difference excludes 0; otherwise the two are not distinguishable on this data.

The school head is Mughal vs Rajasthani only (the single Pahari painting is unlabelled for school). Per-fold means differ from the pooled scores because macro F1 is not additive over folds and some folds hold few minority-class paintings. Interval widths reflect that a few large albums dominate the data.

## Per fold

| Fold | Held-out paintings | Held-out albums | Rajasthani | Ragamala | raga/majority | raga/baseline | raga/final | school/majority | school/baseline | school/final | period/majority | period/baseline | period/final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 166 | 7 | 6 | 6 | 0.327 | 0.438 | 0.394 | 0.491 | 0.647 | 0.586 | 0.0 | 0.242 | 0.319 |
| 2 | 68 | 40 | 14 | 15 | 0.292 | 0.412 | 0.588 | 0.443 | 0.905 | 0.931 | 0.11 | 0.289 | 0.305 |
| 3 | 61 | 43 | 6 | 7 | 0.47 | 0.526 | 0.684 | 0.474 | 0.757 | 0.704 | 0.11 | 0.235 | 0.249 |
| 4 | 60 | 42 | 6 | 7 | 0.313 | 0.327 | 0.389 | 0.474 | 0.815 | 0.739 | 0.087 | 0.211 | 0.208 |
| 5 | 122 | 6 | 6 | 6 | 0.325 | 0.44 | 0.553 | 0.487 | 0.827 | 0.912 | 0.0 | 0.024 | 0.008 |
