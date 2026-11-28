# Phase 10: Final Evaluation, Error Analysis & Feedback Loop

> Held-out test split: 85 paintings from album groups never seen in training. Final model = Phase 7 multi-head classifier on fused features with Phase 8 temperature scaling. Brackets are 95% bootstrap intervals, resampling whole albums.

## 10.1 Quantitative Assessment

### Macro F1 against the majority-class floor (primary measure)

| Head | Test N (albums) | Majority macro F1 | Baseline macro F1 | Final macro F1 | Final balanced acc | Final vs majority | Final vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raga | 85 (73) | 0.236 [0.224, 0.486] | 0.547 [0.401, 0.847] | 0.330 [0.262, 0.685] | 42.4% [31.7, 85.0] | better | not distinguishable |
| School | 85 (73) | 0.475 [0.453, 0.491] | 0.837 [0.681, 0.952] | 0.742 [0.578, 0.868] | 87.3% [70.9, 96.2] | better | not distinguishable |
| Period | 46 (42) | 0.133 [0.100, 0.176] | 0.369 [0.228, 0.517] | 0.344 [0.233, 0.453] | 39.6% [26.1, 57.0] | better | not distinguishable |

*Majority* always predicts the most common training label. About 90% of test paintings are Mughal and Non-Ragamala, so accuracy mostly measures the majority class; macro F1 weighs every class equally and is the primary measure. "Better"/"worse" means the 95% interval of the paired macro-F1 difference excludes 0; otherwise the two cannot be told apart on this test set.

### Accuracy (for reference only)

| Head | Majority acc | Baseline acc | Final acc | Final acc vs floor |
| --- | --- | --- | --- | --- |
| Raga | 89.4% [81.2, 95.7] | 92.9% [87.0, 97.7] | 84.7% [75.6, 92.2] | below floor |
| School | 90.6% [82.9, 96.6] | 94.1% [88.6, 98.8] | 87.1% [79.5, 93.8] | below floor |
| Period | 50.0% [33.3, 66.0] | 60.9% [45.2, 74.0] | 56.5% [43.1, 71.4] | above floor |

### Against the 85–90% target

- **No head meets the target in a meaningful sense.** The target was stated as accuracy, and accuracy on this dataset is dominated by the majority class.
- **Raga, School: final accuracy is below the majority-class floor**, i.e. worse than always guessing the most common label. These heads must not be described as meeting the target.
- **Raga**: macro F1 0.330 [0.262, 0.685]; vs floor 0.236: better; vs baseline 0.547: not distinguishable. Accuracy 84.7% vs floor 89.4%.
- **School**: macro F1 0.742 [0.578, 0.868]; vs floor 0.475: better; vs baseline 0.837: not distinguishable. Accuracy 87.1% vs floor 90.6%.
- **Period**: macro F1 0.344 [0.233, 0.453]; vs floor 0.133: better; vs baseline 0.369: not distinguishable. Accuracy 56.5% vs floor 50.0%.
- A meaningful target should be stated as macro F1 (or per-class recall on Rajasthani and Ragamala) with an interval, agreed before the next evaluation.
- **Artist**: removed from the model — only 5 attributed paintings in training, so a head could only ever predict "Unknown".
- **School** is Mughal vs Rajasthani only. "None of them" (not a Mughal or Rajasthani miniature) comes from the miniature gate; see `miniature_gate_report.md`.

### Grouped cross-validation (train + val)

The test split is small, so the more reliable estimate is 5-fold cross-validation on 477 train + val paintings, holding out whole albums (138 groups). Scores are on the pooled out-of-fold predictions. Details: [`grouped_cv_report.md`](grouped_cv_report.md).

| Head | N | Majority macro F1 | Baseline macro F1 | Final macro F1 | Final per-fold mean ± std | Final vs majority | Final vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raga | 477 | 0.239 [0.217, 0.327] | 0.340 [0.297, 0.516] | 0.365 [0.303, 0.565] | 0.521 ± 0.128 | better | not distinguishable |
| School | 476 | 0.479 [0.432, 0.493] | 0.776 [0.620, 0.911] | 0.743 [0.592, 0.895] | 0.774 ± 0.146 | better | not distinguishable |
| Period | 377 | 0.030 [0.013, 0.117] | 0.229 [0.115, 0.298] | 0.238 [0.144, 0.345] | 0.218 ± 0.125 | better | not distinguishable |

### Per-class F1

| Head | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| raga | Non-Ragamala | 0.99 | 0.89 | 0.94 | 76 |
| raga | Ragamala (Other) | 0.00 | 0.00 | 0.00 | 2 |
| raga | Ragamala (Unspecified) | 0.25 | 0.80 | 0.38 | 5 |
| raga | Shri Raga/Ragini | 0.00 | 0.00 | 0.00 | 2 |
| school | Mughal | 0.99 | 0.87 | 0.92 | 77 |
| school | Rajasthani | 0.41 | 0.88 | 0.56 | 8 |
| period | Akbar Period (c. 1556-1605) | 0.82 | 0.78 | 0.80 | 23 |
| period | Aurangzeb Period (c. 1658-1707) | 0.33 | 0.50 | 0.40 | 4 |
| period | Classical Mughal (16th-17th Century) | 0.00 | 0.00 | 0.00 | 0 |
| period | Jahangir Period (c. 1605-1627) | 0.33 | 0.14 | 0.20 | 7 |
| period | Late Mughal / 18th Century | 0.83 | 0.56 | 0.67 | 9 |
| period | Shah Jahan Period (c. 1628-1658) | 0.00 | 0.00 | 0.00 | 3 |

## 10.2 Error Analysis

### Calibration check: does 70% confidence mean ~70% precision?
- Predictions with confidence in [0.6, 0.8): n=18, mean confidence 68.9%, observed precision 38.9%.
- Predictions with confidence ≥ 0.7: n=169, observed precision 92.9%.
- Pooled over the raga, school and period heads after temperature scaling.

### Most frequent confusions (test split)

| head | true | predicted | count |
| --- | --- | --- | --- |
| school | Mughal | Rajasthani | 10 |
| raga | Non-Ragamala | Ragamala (Unspecified) | 8 |
| period | Akbar Period (c. 1556-1605) | Classical Mughal (16th-17th Century) | 4 |
| period | Jahangir Period (c. 1605-1627) | Aurangzeb Period (c. 1658-1707) | 3 |
| raga | Ragamala (Other) | Ragamala (Unspecified) | 2 |
| period | Aurangzeb Period (c. 1658-1707) | Classical Mughal (16th-17th Century) | 2 |
| period | Jahangir Period (c. 1605-1627) | Akbar Period (c. 1556-1605) | 2 |
| raga | Shri Raga/Ragini | Ragamala (Unspecified) | 2 |
| period | Late Mughal / 18th Century | Jahangir Period (c. 1605-1627) | 2 |
| period | Akbar Period (c. 1556-1605) | Shah Jahan Period (c. 1628-1658) | 1 |

### Artifacts
- Most-confident misclassifications: [`error_analysis/misclassified_test_samples.csv`](error_analysis/misclassified_test_samples.csv)
- Thumbnails with gradient attribution maps: [`error_analysis/error_attribution_maps.png`](error_analysis/error_attribution_maps.png)
- Motif detector overlays: see [`motif_detection_report.md`](motif_detection_report.md)
- Confusion matrices: `multihead_confusion_matrix_{raga,school,period}.png`

## Phase 9 VLM Judge (held-out test split)

Model: `qwen2.5vl:7b (classifier hidden)`; failures/timeouts: 0. The VLM answers raga, school and period only (no artist, no authenticity score). It saw the image and detected motifs, never the file name, collection or the classifier's answer.

Same test paintings, same album-level bootstrap as above. When the VLM answers "uncertain" it is scored as the majority label.

| Head | n | Majority macro F1 | Final model macro F1 | VLM macro F1 | VLM abstained | VLM accuracy | VLM vs majority | VLM vs final model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| School | 85 | 0.475 [0.453, 0.491] | 0.742 [0.578, 0.868] | 0.637 [0.505, 0.762] | 0.0% | 75.3% [64.9, 84.4] | better | not distinguishable |
| Period | 46 | 0.133 [0.100, 0.176] | 0.344 [0.233, 0.453] | 0.185 [0.095, 0.276] | 0.0% | 28.3% [14.3, 41.4] | not distinguishable | worse |
| Raga | 85 | 0.236 [0.224, 0.486] | 0.330 [0.262, 0.685] | 0.236 [0.224, 0.486] | 62.4% | 89.4% [81.2, 95.7] | not distinguishable | worse |

Reading this: the VLM is a cross-check and a source of written rationales, not a better classifier. Look at what it actually answers (`vlm_eval_cases.json`): whether it names a raga at all, and how often it calls Mughal paintings Rajasthani.

- Classifier/VLM agreement: 74.1%; routed to expert review: 70.6%.
- See [`vlm_reasoning_benchmark.md`](vlm_reasoning_benchmark.md) for the prompt and per-case scoring.

## 10.3 Human-in-the-Loop Feedback Loop
- Cases where the VLM and classifiers disagree, or confidence < 0.70, are queued in [`expert_review/review_queue.jsonl`](expert_review/review_queue.jsonl) with a review card each.
- Experts record corrections with `python review_feedback.py correct <image_id> --target <head> --value <label> --reviewer <name>`; they are stored in `data/feedback/expert_feedback.jsonl`.
- Corrections are applied automatically whenever the frozen splits load; `python review_feedback.py retrain` re-runs Phases 3 → 7 → 8, grouped CV and Phase 10 on the corrected labels.
