# Mughal Miniature & Ragamala Analysis

End-to-end pipeline (checklist Phases 1–10) for classifying Indian miniature paintings by
**raga, school, period and artist**, with a calibrated classifier, a Qwen vision-language
judge grounded in an art-historical knowledge base, and an expert-review feedback loop.

## Setup

```bash
pip install -r requirements.txt
ollama pull qwen2.5vl:7b        # vision model for Phase 9 (~2 min/painting on a 4 GB GPU)
```

## Run

```bash
python run_all.py               # all phases (Phase 9 on all 85 test paintings: ~3 h with the 7B model on a 4 GB GPU)
python run_all.py --skip_vlm    # everything except the VLM
python run_all.py --from 7      # resume from a phase
python tests/test_phase10_feedback_eval.py   # each tests/*.py file runs standalone
```

Start with `reports/final_evaluation_report.md`.

## Predict one image

```bash
python predict.py path/to/painting.jpg          # Mughal / Rajasthani / None of them, with probabilities
python predict.py path/to/painting.jpg --json   # same, as JSON (src/predictor.py for a web backend)
```

The answer is one of three, and the probabilities sum to 1:

- **P(None of them) = 1 − P(miniature)** from the calibrated miniature gate (`src/ood.py`,
  fitted by `run_gate_calibration.py`): a logistic regression on similarity to the 5 nearest
  training paintings and CLIP's "miniature painting" log-odds against photos, selfies, other
  art and documents.
- **P(Mughal), P(Rajasthani) = P(miniature) × the calibrated school head.**

Period and raga are shown as hints only when the answer is Mughal or Rajasthani. There is no
artist head. On held-out data the gate accepts all 169 val/test paintings and rejects 161 of 162
non-miniature images, including 106 of 107 selfies, portraits and group photos from Wikimedia
Commons (`reports/miniature_gate_report.md`). The miss was a costumed figure in an antiques shop:
ornate costumes and temple interiors are the hard cases. Negatives live in `data/negatives/`
(git-ignored; the downloaded photos' sources and licenses are in
`data/negatives/web_people/SOURCES.json`); add more and rerun `python run_gate_calibration.py`.

## Layout

| Path | Contents |
| --- | --- |
| `data/raw/` | 564 images + captions |
| `data/metadata/` | manifest, validation report, frozen leak-free `train/val/test_split.jsonl` |
| `data/processed/motifs/` | YOLO-World motif crops + `detected_motifs_manifest.jsonl` |
| `data/cache/` | ViT embeddings and fused features (validated by image ID) |
| `data/feedback/` | expert corrections (`expert_feedback.jsonl`) |
| `models/` | baseline, multi-head checkpoint, temperature scalers |
| `reports/` | per-phase reports, confusion matrices, error analysis, expert-review cards |
| `knowledge_base/` | Dhyana verses, school and period profiles, retriever |
| `docs/` | project PDFs |
| `logs/` | run logs |

## Labels ("honest heads")

The real dataset has very few raga and artist labels, so targets are normalized in
`src/dataset.py::normalize_targets`:

- **raga**: `None` → `Non-Ragamala`; ragas with < 3 paintings → `Ragamala (Other)`
- **period**: `Unknown` → missing (excluded from training and scoring for that head only)
- **school**: Mughal vs Rajasthani only; the single Pahari painting is unlabelled for school
- **artist**: no model head (only 5 attributed training paintings)

Because classes are heavily imbalanced, compare **macro F1 against the majority-class floor**,
not raw accuracy. Phase 10 reports every macro F1 with a 95% album-level bootstrap interval
(`src/stats.py`) and says whether the model is better than the floor and the baseline, or not
distinguishable from them. The 85-painting test split is too small to rank models, so
`run_grouped_cv.py` (grouped 5-fold CV on train + val) is reported alongside it. The artist head is
not evaluated or served.

## Expert feedback loop (Phase 10.3)

```bash
python review_feedback.py pending
python review_feedback.py show <image_id>
python review_feedback.py correct <image_id> --target period --value "Jahangir Period (c. 1605-1627)" --reviewer "Name"
python review_feedback.py retrain   # re-runs Phases 3 → 7 → 8 → 10 with corrections applied
```

## Notes

- Always import `sklearn`/`src` modules **before** `torch` in ad-hoc scripts: the reverse order
  segfaults on this Windows setup (OpenMP clash).
- `run_pipeline.py` stages from `Dataset/`; it skips the copy if `data/raw` is already staged.
- `reports/_synthetic_archive/` and `data/_synthetic_archive/` hold the old outputs from the
  synthetic sample, kept for reference only.

## VLM comparison

```bash
python run_vlm_reasoning.py --model_name qwen2.5vl:7b --timeout 1800 --image_ids_file data/metadata/vlm_comparison_sample.txt --output_dir reports/vlm_7b_sample
python run_vlm_reasoning.py --model_name qwen2.5vl:7b --timeout 1800 --hide_classifier --image_ids_file data/metadata/vlm_comparison_sample.txt --output_dir reports/vlm_7b_blind_sample
python compare_vlm_runs.py reports/vlm_7b_sample/vlm_eval_cases.json reports/vlm_7b_blind_sample/vlm_eval_cases.json
```

The VLM answers **raga, school and period only**. It is not asked for an artist (5 attributed
paintings in the data) or an "authenticity score" (nothing in the pipeline measures forgeries or
copies), and the system prompt tells it not to judge either. The old split-v1 VLM results, which
still contain those fields, are archived in `reports/_split_v1/vlm/` (see its README) and should not
be cited.

Current blind run (`qwen2.5vl:7b --hide_classifier`, all 85 test paintings, 0 failures; Phase 10
report): school macro F1 0.64 [0.50, 0.76], better than the floor but not distinguishable from the
classifier (0.74). It finds all 8 Rajasthani paintings but calls 21 of 77 Mughal ones Rajasthani.
It never names a raga (it says "uncertain" or Non-Ragamala), and it answers "Jahangir" for most
periods, so on raga and period it is worse than the classifier. Use it as a school cross-check
and for written rationales only.
