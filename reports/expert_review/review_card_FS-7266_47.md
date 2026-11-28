# Expert Review Card: FS-7266_47
- **Timestamp**: 2026-11-22T06:40:24.256644
- **Image Path**: `C:\Users\anush\Documents\Academic\Sem 7\BTP\data\raw\images\FS-7266_47.jpg`
- **Status**: `pending_human_review`

## Flagged Trigger Reason
> [!WARNING]
> Raga confidence (0.50) below threshold (0.70)

## Comparison: Classifier vs VLM Judge

| Target | Statistical Vision Classifier Top-1 | Multimodal VLM Prediction | Ground Truth (if available) | Agreement |
| --- | --- | --- | --- | --- |
| **Raga** | Ragamala (Unspecified) (35.1%) | uncertain (50.0%) | Non-Ragamala | DISAGREE |
| **School** | Rajasthani (68.6%) | Rajasthani (80.0%) | Mughal | MATCH |
| **Period** | Akbar Period (c. 1556-1605) (58.1%) | Jahangir Period (c. 1605-1627) (70.0%) | None | DISAGREE |

## Cited Region Evidence (VLM)

- **crop_1 (building)**: The building features intricate decorative floral and calligraphic borders with real gold leaf illumination. *(Supports: Rajasthani style)*

## Synthesis & Rationale
This painting exhibits characteristics typical of the Jahangir Period in Rajasthan, such as intricate decorative borders with real gold leaf illumination. The architectural representation is accurate to red sandstone structures seen during this period. However, the classifier predicts 'Mughal', which does not align with visible evidence supporting Rajasthani style.

---
## Human Curator Action
- [ ] Confirm VLM Identification
- [ ] Confirm Statistical Classifier Top-1
- [ ] Provide Correct Identification: _______________
- [ ] Notes / Feedback: ____________________________
