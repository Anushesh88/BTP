# Multimodal VLM Reasoning Benchmark Report

> **Model Architecture**: Qwen Open-Source VLM + Domain-Specific Grounded Knowledge Base.
> **Evaluation Focus**: Dual scoring of **Answer Correctness** AND **Evidence Citation Validity**.

## Overall Benchmark Performance

- **Paintings Evaluated in Held-Out Set**: 85
- **Mean Evidence Citation Correctness**: **0.00%** (Proportion of cited visual motifs verified against canonical Sanskrit Dhyana verses)
- **Classifier vs VLM Agreement Rate**: **74.12%**
- **Expert Review Routing Rate**: **70.59%** (Ambiguous/disputed cases safely flagged for human connoisseurs)

## Target Head Accuracy & Abstention / Uncertainty

| Target Attribute | Answer Top-1 Accuracy | Abstention / 'Uncertain' Rate | Accuracy When Answered | Labelled Cases |
| --- | --- | --- | --- | --- |
| **Raga** | 36.47% | 62.35% | 96.88% | 85 |
| **School** | 75.29% | 0.00% | 75.29% | 85 |
| **Period** | 28.26% | 0.00% | 28.26% | 46 |

## Human-in-the-Loop & Fine-Tuning Strategy

- **Dispute Routing**: Every case where the VLM and vision classifiers disagree or confidence is low has been routed to [`reports/expert_review/review_queue.jsonl`](expert_review/review_queue.jsonl).
- **Fine-Tuning Recommendation**: Only initiate parameter fine-tuning on the VLM after thousands of expert-curated corrections are logged in the review queue. Until then, prompt engineering with Dhyana retrieval is more cost-efficient and avoids catastrophic forgetting.
