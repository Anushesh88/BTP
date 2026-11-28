# Expert Review Card: FS-5813_06
- **Timestamp**: 2026-11-22T06:41:57.162148
- **Image Path**: `C:\Users\anush\Documents\Academic\Sem 7\BTP\data\raw\images\FS-5813_06.jpg`
- **Status**: `pending_human_review`

## Flagged Trigger Reason
> [!WARNING]
> School conflict: Classifier top-1='Mughal' (p=0.98) vs VLM='Rajasthani' (conf=0.75); Raga confidence (0.30) below threshold (0.70)

## Comparison: Classifier vs VLM Judge

| Target | Statistical Vision Classifier Top-1 | Multimodal VLM Prediction | Ground Truth (if available) | Agreement |
| --- | --- | --- | --- | --- |
| **Raga** | Non-Ragamala (99.1%) | uncertain (30.0%) | Non-Ragamala | DISAGREE |
| **School** | Mughal (98.4%) | Rajasthani (75.0%) | Mughal | DISAGREE |
| **Period** | Classical Mughal (16th-17th Century) (27.6%) | Jahangir Period (c. 1605-1627) (80.0%) | None | DISAGREE |

## Cited Region Evidence (VLM)

- **crop_1 (pavilion)**: A simple architectural structure with a flat roof *(Supports: )*

## Synthesis & Rationale
The painting exhibits features typical of the Jahangir Period in Rajasthan, such as muted naturalism and individualized facial expressions. However, it does not align with the architectural representation or color palette associated with Mughal art during this period. The presence of a simple pavilion structure further supports its Rajasthani origin.

---
## Human Curator Action
- [ ] Confirm VLM Identification
- [ ] Confirm Statistical Classifier Top-1
- [ ] Provide Correct Identification: _______________
- [ ] Notes / Feedback: ____________________________
