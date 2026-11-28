# Expert Review Card: portrait_of_raja_bikramajit_c_1620
- **Timestamp**: 2026-11-22T07:05:18.611850
- **Image Path**: `C:\Users\anush\Documents\Academic\Sem 7\BTP\data\raw\images\portrait_of_raja_bikramajit_c_1620.jpg`
- **Status**: `pending_human_review`

## Flagged Trigger Reason
> [!WARNING]
> School conflict: Classifier top-1='Mughal' (p=0.98) vs VLM='Rajasthani' (conf=0.75); Raga confidence (0.30) below threshold (0.70)

## Comparison: Classifier vs VLM Judge

| Target | Statistical Vision Classifier Top-1 | Multimodal VLM Prediction | Ground Truth (if available) | Agreement |
| --- | --- | --- | --- | --- |
| **Raga** | Non-Ragamala (97.8%) | uncertain (30.0%) | Non-Ragamala | DISAGREE |
| **School** | Mughal (97.6%) | Rajasthani (75.0%) | Mughal | DISAGREE |
| **Period** | Aurangzeb Period (c. 1658-1707) (27.0%) | Jahangir Period (c. 1605-1627) (80.0%) | Jahangir Period (c. 1605-1627) | DISAGREE |

## Cited Region Evidence (VLM)

- **crop_4 (turban)**: The turban is depicted in a detailed manner typical of Rajasthani paintings. *(Supports: Rajasthani style)*

## Synthesis & Rationale
The painting exhibits characteristics of the Rajasthani style, such as a three-quarter profile with naturalistic facial features. The rich color palette and use of gold accents are also indicative of this period in Rajasthan's art history. However, there is a strong classifier prediction for 'Mughal', which may be due to stylistic similarities or other factors not fully captured by the visual evidence alone.

---
## Human Curator Action
- [ ] Confirm VLM Identification
- [ ] Confirm Statistical Classifier Top-1
- [ ] Provide Correct Identification: _______________
- [ ] Notes / Feedback: ____________________________
