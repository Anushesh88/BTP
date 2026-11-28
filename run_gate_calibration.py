"""
Fit the miniature gate's P(miniature) (src/ood.py) and report how often it is wrong.

Positives: the dataset's paintings. Training paintings get their nearest-painting similarity
computed against the *other albums* only (same group_key masked out), so they look like the
unseen albums the gate meets in practice; val + test paintings are held out entirely.
Negatives (non-miniature images):
  - data/negatives/**           your own images (photos, selfies, other art) — add more here
  - scikit-image's bundled sample images (no download)
  - C:\\Windows\\Web wallpapers and lock-screen photos, when present
The negatives are scored by 5-fold cross-validation, so every reported negative was unseen.

  python run_gate_calibration.py
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.dataset import load_frozen_splits
from src.evaluate import format_markdown_table
from src.ood import MINIATURE_PROMPTS, OTHER_PROMPTS, MiniatureGate, gate_features
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_gate_calibration")

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# Bundled with scikit-image (others trigger a download)
SKIMAGE_SAMPLES = ["astronaut", "chelsea", "coffee", "rocket", "cat", "camera", "page", "text", "clock", "coins",
                   "moon", "immunohistochemistry", "retina", "colorwheel", "logo", "horse", "hubble_deep_field",
                   "brick", "grass", "gravel"]


def to_rgb(arr) -> Image.Image:
    a = np.asarray(arr)
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    if a.dtype != np.uint8:
        a = (255 * (a - a.min()) / (a.max() - a.min() + 1e-8)).astype(np.uint8)
    return Image.fromarray(a).convert("RGB")


def load_negatives(dirs):
    import skimage.data
    items = []
    for name in SKIMAGE_SAMPLES:
        items.append((f"skimage:{name}", "skimage", lambda n=name: to_rgb(getattr(skimage.data, n)())))
    seen = set()
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                key = f.stem.split("_")[0]  # Windows ships some wallpapers twice (img0.jpg, img0_1920x1200.jpg)
                if "Windows" in str(d) and key in seen:
                    continue
                seen.add(key)
                items.append((str(f), d.name, lambda p=f: Image.open(p).convert("RGB")))
    return items


def main():
    p = argparse.ArgumentParser(description="Calibrate the miniature gate")
    p.add_argument("--splits_dir", default="data/metadata")
    p.add_argument("--cache_dir", default="data/cache")
    p.add_argument("--negatives", nargs="*", default=["data/negatives", r"C:\Windows\Web"])
    p.add_argument("--models_dir", default="models")
    p.add_argument("--reports_dir", default="reports")
    args = p.parse_args()

    gate = MiniatureGate(calibration_file="__none__")
    train_df, val_df, test_df = load_frozen_splits(args.splits_dir)

    # Positive signals --------------------------------------------------------------------
    cache = Path(args.cache_dir)
    clip_cache = cache / "clip_vitb32_paintings.npz"
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    if clip_cache.exists() and list(np.load(clip_cache, allow_pickle=True)["image_ids"]) == list(all_df.image_id):
        clip_emb = np.load(clip_cache, allow_pickle=True)["embeddings"]
    else:
        logger.info(f"Encoding {len(all_df)} paintings with CLIP ViT-B/32 ...")
        clip_emb = np.stack([gate.clip_image_embedding(Image.open(f).convert("RGB")) for f in all_df.file_path])
        np.savez(clip_cache, embeddings=clip_emb, image_ids=all_df.image_id.values)
    clip_p_all = gate.clip_miniature_prob(clip_emb)

    vit = {s: np.load(cache / f"embeddings_{s}_vit_b_16.npz", allow_pickle=True)["embeddings"] for s in ("train", "val", "test")}
    g = train_df.group_key.astype(str).to_numpy()
    same_group = g[:, None] == g[None, :]
    knn_train = gate.knn_similarity(vit["train"], exclude=same_group)
    knn_held = gate.knn_similarity(np.vstack([vit["val"], vit["test"]]))
    n_tr = len(train_df)
    X_pos_train = gate_features(knn_train, clip_p_all[:n_tr])
    X_pos_held = gate_features(knn_held, clip_p_all[n_tr:])

    # Negative signals --------------------------------------------------------------------
    negs = load_negatives(args.negatives)
    logger.info(f"Scoring {len(negs)} negative images ...")
    neg_rows = []
    for name, source, load in negs:
        img = load()
        with torch.no_grad():
            v = gate.vit(gate.vit_tf(img).unsqueeze(0).to(gate.device)).cpu().numpy()[0]
        neg_rows.append({"image": name, "source": source, "knn": float(gate.knn_similarity(v)[0]),
                         "clip_p": float(gate.clip_miniature_prob(gate.clip_image_embedding(img))[0])})
    neg = pd.DataFrame(neg_rows)
    X_neg = gate_features(neg.knn.values, neg.clip_p.values)

    def fit(Xp, Xn):
        X = np.vstack([Xp, Xn])
        y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
        mean, std = X.mean(0), X.std(0) + 1e-8
        lr = LogisticRegression(class_weight="balanced", C=1.0).fit((X - mean) / std, y)
        return {"mean": mean.tolist(), "std": std.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}

    def prob(cal, X):
        z = (X - np.array(cal["mean"])) / np.array(cal["std"])
        return 1 / (1 + np.exp(-(z @ np.array(cal["coef"]) + cal["intercept"])))

    # Held-out estimates: negatives by 5-fold CV, val/test paintings never seen
    neg["p_miniature_cv"] = np.nan
    n_splits = min(5, len(neg))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(X_neg, neg.source):
        neg.loc[te, "p_miniature_cv"] = prob(fit(X_pos_train, X_neg[tr]), X_neg[te])
    cal = fit(X_pos_train, X_neg)
    p_held = prob(cal, X_pos_held)

    cal.update({
        "features": ["knn_similarity", "clip_logodds"], "k": gate.k,
        "clip_prompts": {"miniature": MINIATURE_PROMPTS, "other": OTHER_PROMPTS},
        "n_positive_train": int(len(X_pos_train)), "n_negative": int(len(X_neg)),
        "heldout_paintings_accepted": float((p_held >= 0.5).mean()),
        "heldout_negatives_rejected": float((neg.p_miniature_cv < 0.5).mean()),
    })
    Path(args.models_dir).mkdir(exist_ok=True)
    with open(Path(args.models_dir) / "miniature_gate.json", "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)

    reports = Path(args.reports_dir)
    neg.sort_values("p_miniature_cv", ascending=False).to_csv(reports / "miniature_gate_negatives.csv", index=False)
    by_source = neg.groupby("source").agg(n=("image", "size"), rejected=("p_miniature_cv", lambda s: f"{(s < 0.5).mean()*100:.0f}%"),
                                           max_p=("p_miniature_cv", lambda s: f"{s.max():.3f}")).reset_index()
    md = [
        "# Miniature Gate (\"None of them\")",
        "",
        "> P(miniature) is a logistic regression on two signals: mean ViT similarity to the 5 nearest training "
        "paintings, and CLIP's log-odds for \"miniature painting\" against photos, selfies, other art styles and documents. "
        "The prediction is P(Mughal) = P(miniature)·P(Mughal | miniature), P(Rajasthani) likewise, and "
        "P(None of them) = 1 − P(miniature).",
        "",
        "## Held-out error rates",
        "",
        f"- **Paintings accepted**: {(p_held >= 0.5).mean()*100:.1f}% of {len(p_held)} val + test paintings "
        f"(lowest P(miniature) {p_held.min():.3f}).",
        f"- **Non-miniature images rejected**: {(neg.p_miniature_cv < 0.5).mean()*100:.1f}% of {len(neg)} images "
        "(5-fold cross-validated, highest P(miniature) "
        f"{neg.p_miniature_cv.max():.3f}).",
        "",
        format_markdown_table(by_source),
        "",
        "## Limits",
        "",
        f"- {len(neg)} negative images ({int((neg.source == 'negatives').sum())} from `data/negatives/`). The error "
        "rates above are only as good as this set. Highest-scoring negatives (see the CSV) are the hard cases: ornate "
        "costumes, puppets, gilded temple interiors and other richly decorated scenes look like miniatures to both "
        "signals. Add more such images to `data/negatives/` and rerun `python run_gate_calibration.py`.",
        "- Other miniature schools (Pahari, Deccan, Persian) look like miniatures and will pass the gate; the school head "
        "then has to call them Mughal or Rajasthani. The dataset has one Pahari painting, too few to learn a separate class.",
        "",
        f"Per-image scores: [`miniature_gate_negatives.csv`](miniature_gate_negatives.csv). Model: `models/miniature_gate.json`.",
    ]
    with open(reports / "miniature_gate_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    logger.info(f"Gate: {cal['heldout_paintings_accepted']*100:.1f}% paintings accepted, "
                f"{cal['heldout_negatives_rejected']*100:.1f}% negatives rejected. Report: {reports / 'miniature_gate_report.md'}")


if __name__ == "__main__":
    main()
