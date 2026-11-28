"""
Classify one image as Mughal, Rajasthani, or None of them, with probabilities.

  python predict.py path/to/image.jpg
  python predict.py path/to/image.jpg --json      # machine-readable output (e.g. for the website)

P(None of them) = 1 - P(miniature) from the calibrated miniature gate (src/ood.py); the school
head then splits P(miniature) between Mughal and Rajasthani. The three probabilities sum to 1.
Period and raga are shown as secondary details only when the verdict is Mughal or Rajasthani.
See src/predictor.py.
"""

import argparse
import json
import logging
import warnings

from src.predictor import NONE_LABEL, MiniaturePredictor


def main():
    p = argparse.ArgumentParser(description="Mughal / Rajasthani / None of them, with probabilities")
    p.add_argument("image")
    p.add_argument("--models_dir", default="models")
    p.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = p.parse_args()
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")

    r = MiniaturePredictor(args.models_dir).predict(args.image)
    if args.json:
        print(json.dumps(r, indent=2))
        return

    print(f"\nPrediction: {r['label']}\n")
    for name, prob in sorted(r["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"  {name:13s} {prob * 100:5.1f}%")
    g = r["gate"]
    print(f"\nP(miniature) {r['p_miniature']:.3f} — similarity to training paintings {g['knn_similarity']:.2f}, "
          f"CLIP miniature probability {g['clip_miniature_prob']:.2f} ({g['reason']})")
    if r["label"] != NONE_LABEL:
        print("\nDetails (if it is a miniature; weak heads, treat as hints):")
        for head, cands in r["details"].items():
            print(f"  {head.capitalize():7s} " + ", ".join(f"{c} {v * 100:.1f}%" for c, v in cands.items()))


if __name__ == "__main__":
    main()
