"""
Grouped 5-fold cross-validation on train + val (477 paintings), holding out whole albums.

The 85-painting test split is too small to rank models (one Rajasthani painting moves school
macro F1 by ~0.1), so this is the main evidence for model choice and for the headline numbers
in reports/final_evaluation_report.md. Compares, per fold and on the pooled out-of-fold
predictions:

  - majority class (always predict the most common training label)
  - Phase 3 baseline: logistic regression on frozen ViT-B/16 embeddings
  - Phase 7 final model: multi-head MLP on the 1632-dim fused features

Pooled out-of-fold scores get 95% album-level bootstrap intervals (src/stats.py).
Uses the cached features in data/cache; run Phases 3 and 7 first.

  python run_grouped_cv.py
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.baseline_classifier import BaselineMultiHeadClassifier
from src.dataset import load_frozen_splits
from src.evaluate import format_markdown_table
from src.feature_extractor import extract_embeddings_for_split
from src.feature_fusion import DualBranchFusionPipeline
from src.stats import METRICS, bootstrap_metrics, fmt_ci, verdict
import torch  # after sklearn/src: the reverse order segfaults on this Windows setup
from src.multihead_classifier import MultiHeadTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_grouped_cv")

HEADS = ["raga", "school", "period"]  # same heads as the shipped Phase 7 model (no artist head)
TRAIN_TARGETS = HEADS
PREDICTORS = ["majority", "baseline", "final"]


def main():
    p = argparse.ArgumentParser(description="Grouped 5-fold CV on train+val")
    p.add_argument("--splits_dir", default="data/metadata")
    p.add_argument("--cache_dir", default="data/cache")
    p.add_argument("--reports_dir", default="reports")
    p.add_argument("--motifs_manifest", default="data/processed/motifs/detected_motifs_manifest.jsonl")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=2000)
    args = p.parse_args()
    logging.getLogger("src").setLevel(logging.WARNING)

    train_df, val_df, _ = load_frozen_splits(args.splits_dir)
    fusion = DualBranchFusionPipeline(backbone_model_name="vit_b_16")
    feats, embs = [], []
    for name, d in (("train", train_df), ("val", val_df)):
        X, _ = fusion.extract_dataset_fused_features(
            df=d, motifs_manifest_path=args.motifs_manifest,
            cache_file=Path(args.cache_dir) / f"fused_{name}_vit_b_16.npz")
        E, _ = extract_embeddings_for_split(df=d, split_name=name, model_name="vit_b_16", cache_dir=args.cache_dir)
        feats.append(X)
        embs.append(E)
    df = pd.concat([train_df, val_df], ignore_index=True)
    X_fused, X_emb = np.vstack(feats), np.vstack(embs)
    groups = df["group_key"].astype(str).values

    oof = {h: {k: np.empty(len(df), dtype=object) for k in PREDICTORS} for h in HEADS}
    fold_rows = []
    # Stratify on school x Ragamala so every fold holds out some Rajasthani and Ragamala paintings.
    # No shuffling: with shuffle=True the two huge groups (Tuti-nama 160, detail studies 116) left
    # two folds with only 6-7 paintings each.
    strat = df["school"].fillna("Other").astype(str) + "|" + (df["raga"] != "Non-Ragamala").astype(str)
    skf = StratifiedGroupKFold(n_splits=args.folds)

    for fold, (tr, te) in enumerate(skf.split(X_fused, strat, groups)):
        torch.manual_seed(args.seed + fold)
        np.random.seed(args.seed + fold)
        d_tr, d_te = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)

        # Early stopping uses an inner album-level split of the training folds, never the held-out fold
        inner_tr, inner_es = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed + fold)
                                  .split(tr, groups=groups[tr]))
        trainer = MultiHeadTrainer(input_dim=X_fused.shape[1], targets=TRAIN_TARGETS, hidden_dim=128,
                                   dropout_p=0.5, lr=1e-3, weight_decay=1e-2)
        trainer.train_model(X_fused[tr][inner_tr], d_tr.iloc[inner_tr].reset_index(drop=True),
                            X_fused[tr][inner_es], d_tr.iloc[inner_es].reset_index(drop=True),
                            epochs=args.epochs, batch_size=16, patience=12)
        final_pred = trainer.predict(X_fused[te])

        baseline = BaselineMultiHeadClassifier(targets=HEADS, class_weight="balanced").fit(X_emb[tr], d_tr)
        base_pred = baseline.predict(X_emb[te])

        row = {"Fold": fold + 1, "Held-out paintings": len(te), "Held-out albums": len(set(groups[te])),
               "Rajasthani": int((d_te["school"] == "Rajasthani").sum()),
               "Ragamala": int((d_te["raga"] != "Non-Ragamala").sum())}
        for h in HEADS:
            majority = d_tr[h].dropna().astype(str).value_counts().idxmax()
            preds = {"majority": np.full(len(te), majority, dtype=object),
                     "baseline": np.asarray(base_pred[h], dtype=object),
                     "final": np.asarray(final_pred[h], dtype=object)}
            for k in PREDICTORS:
                oof[h][k][te] = preds[k]
            mask = d_te[h].notna().values
            y = d_te[h][mask].astype(str).values
            for k in PREDICTORS:
                row[f"{h}/{k}"] = METRICS["macro_f1"](y, preds[k][mask]) if mask.any() else np.nan
        fold_rows.append(row)
        logger.info(f"Fold {fold + 1}: " + ", ".join(f"{h} F1 {row[f'{h}/final']:.3f}" for h in HEADS))

    folds = pd.DataFrame(fold_rows)
    summary = {"n_paintings": len(df), "n_albums": int(len(set(groups))), "folds": args.folds,
               "per_fold": fold_rows, "fold_mean_std": {}, "pooled_oof": {}}
    for h in HEADS:
        summary["fold_mean_std"][h] = {k: {"mean": float(folds[f"{h}/{k}"].mean()), "std": float(folds[f"{h}/{k}"].std())}
                                       for k in PREDICTORS}
        mask = df[h].notna().values
        summary["pooled_oof"][h] = bootstrap_metrics(
            df[h][mask].astype(str).values, {k: oof[h][k][mask] for k in PREDICTORS},
            groups=groups[mask], n_boot=args.n_boot, seed=args.seed, reference="majority")
        b = bootstrap_metrics(df[h][mask].astype(str).values, {k: oof[h][k][mask] for k in ("baseline", "final")},
                              groups=groups[mask], n_boot=args.n_boot, seed=args.seed, reference="baseline")
        summary["pooled_oof"][h]["final"]["macro_f1_minus_baseline"] = b["final"]["macro_f1_minus_baseline"]
        summary["pooled_oof"][h]["n"] = int(mask.sum())

    reports = Path(args.reports_dir)
    with open(reports / "grouped_cv.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    mean_rows = []
    for h in HEADS:
        s = summary["fold_mean_std"][h]
        mean_rows.append({"Head": h.capitalize(), **{k.capitalize(): f"{s[k]['mean']:.3f} ± {s[k]['std']:.3f}" for k in PREDICTORS}})
    pooled_rows = []
    for h in HEADS:
        r = summary["pooled_oof"][h]
        pooled_rows.append({
            "Head": h.capitalize(), "N": r["n"],
            "Majority macro F1": fmt_ci(r["majority"]["macro_f1"]),
            "Baseline macro F1": fmt_ci(r["baseline"]["macro_f1"]),
            "Final macro F1": fmt_ci(r["final"]["macro_f1"]),
            "Final balanced acc": fmt_ci(r["final"]["balanced_accuracy"], pct=True),
            "Final vs majority": verdict(r["final"]["macro_f1_minus_majority"]),
            "Final vs baseline": verdict(r["final"]["macro_f1_minus_baseline"]),
        })
    md = [
        "# Grouped Cross-Validation (train + val)",
        "",
        f"> {summary['n_paintings']} paintings in {summary['n_albums']} album groups, {args.folds} folds; whole albums are held out "
        "in each fold, stratified by school × Ragamala. Early stopping uses an inner album-level split of the training folds. "
        "Artist is not evaluated (too few attributed paintings).",
        "",
        "Fold sizes are uneven because two groups are very large (Tuti-nama, 160 folios; detail studies, 116 crops), and "
        "per-fold macro F1 is noisy when a fold holds only a handful of minority-class paintings. The pooled "
        "out-of-fold scores are therefore the headline numbers.",
        "",
        "## Macro F1 per fold (mean ± std over folds)",
        "",
        format_markdown_table(pd.DataFrame(mean_rows)),
        "",
        "## Pooled out-of-fold predictions, with 95% album-level bootstrap intervals",
        "",
        format_markdown_table(pd.DataFrame(pooled_rows)),
        "",
        "\"Better\"/\"worse\" means the 95% interval of the paired macro-F1 difference excludes 0; otherwise the two are "
        "not distinguishable on this data.",
        "",
        "The school head is Mughal vs Rajasthani only (the single Pahari painting is unlabelled for school). "
        "Per-fold means differ from the pooled scores because macro F1 is not additive over folds and some folds "
        "hold few minority-class paintings. Interval widths reflect that a few large albums dominate the data.",
        "",
        "## Per fold",
        "",
        format_markdown_table(folds.round(3).astype(object)),
    ]
    with open(reports / "grouped_cv_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    logger.info(f"Grouped CV report: {reports / 'grouped_cv_report.md'}")


if __name__ == "__main__":
    main()
