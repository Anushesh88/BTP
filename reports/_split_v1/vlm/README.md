# Archived Phase 9 VLM outputs (split v1) — do not cite

These were produced before the split-v2 leak fix, mostly with `qwen2.5vl:3b` (since removed), and
with an older prompt that also asked the VLM for:

- **`predicted_artist`** — the dataset has only 5 attributed paintings, so nothing can check it;
- **`authenticity_score` (0–100)** — nothing in the pipeline measures forgeries or copies. The
  model answered mostly round numbers (85, 75), and 50 was a placeholder written whenever the VLM
  reply could not be parsed.

Both fields have been removed from the prompt and schema. Kept for reference only; rerun Phase 9
(`python run_vlm_reasoning.py --hide_classifier`) for current results.
