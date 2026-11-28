"""
Single-image prediction: Mughal / Rajasthani / None of them, with probabilities.

    P(None of them) = 1 - P(miniature)                          (miniature gate, src/ood.py)
    P(Mughal)       = P(miniature) * P(Mughal | miniature)       (calibrated school head)
    P(Rajasthani)   = P(miniature) * P(Rajasthani | miniature)

The three sum to 1. Raga and period are returned as secondary details, conditional on the image
being a miniature, and only when the verdict is Mughal or Rajasthani.

Usable from a web backend:

    from src.predictor import MiniaturePredictor
    result = MiniaturePredictor().predict("upload.jpg")
"""

import logging
from pathlib import Path
from typing import Dict, Union

import cv2
import numpy as np

from src.feature_fusion import DualBranchFusionPipeline
from src.motif_detector import DETECTION_PROMPTS, MultiWindowMotifPipeline, OpenVocabMotifDetector
from src.ood import MiniatureGate
from src.preprocessing import PaintingPreprocessor, SlidingWindowGenerator
import torch
from src.calibration import MultiHeadTemperatureScaler
from src.multihead_classifier import MultiHeadTrainer

logger = logging.getLogger(__name__)

NONE_LABEL = "None of them"
SCHOOL_LABELS = ("Mughal", "Rajasthani")
DETAIL_HEADS = ("period", "raga")


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


class MiniaturePredictor:
    def __init__(self, models_dir: Union[str, Path] = "models", max_crops: int = 6):
        models_dir = Path(models_dir)
        self.gate = MiniatureGate(calibration_file=models_dir / "miniature_gate.json")
        self.trainer = MultiHeadTrainer.load_checkpoint(models_dir / "multihead_fused_classifier.pt")
        missing = [s for s in SCHOOL_LABELS if s not in self.trainer.label_encoders["school"].classes_]
        if missing or len(self.trainer.label_encoders["school"].classes_) != len(SCHOOL_LABELS):
            raise ValueError(f"School head must be exactly {SCHOOL_LABELS}, got "
                             f"{list(self.trainer.label_encoders['school'].classes_)}; retrain Phase 7.")
        temps = models_dir / "temperature_scalers.json"
        self.scaler = MultiHeadTemperatureScaler.load(temps) if temps.exists() else None
        self.fusion = DualBranchFusionPipeline(backbone_model_name="vit_b_16")
        self.detector = OpenVocabMotifDetector(custom_classes=DETECTION_PROMPTS, conf_threshold=0.15)
        self.max_crops = max_crops

    def _motif_crops(self, img_rgb: np.ndarray):
        """Phase 5 settings: canvas capped at 1280 px, 640 px windows, confidence 0.15."""
        enhanced = PaintingPreprocessor(denoise_method="median").process(resize_max(img_rgb, 1280))
        windows = SlidingWindowGenerator(window_size=(640, 640), stride=(320, 320)).extract_windows(enhanced)
        dets = MultiWindowMotifPipeline(self.detector, global_iou_threshold=0.40, min_confidence=0.15) \
            .detect_painting_motifs(enhanced, windows)
        h, w = enhanced.shape[:2]
        crops, labels = [], []
        for d in dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 >= 5 and y2 - y1 >= 5:
                crops.append(enhanced[y1:y2, x1:x2])
                labels.append(d["label"])
        return crops[: self.max_crops], labels[: self.max_crops]

    def _head_probs(self, image_path) -> (Dict[str, Dict[str, float]], list):
        preproc = PaintingPreprocessor(denoise_method="none")
        rgb = preproc.load_and_convert_rgb(str(image_path))
        crops, labels = self._motif_crops(rgb)
        fused = self.fusion.extract_image_features(resize_max(rgb, 1024), crop_images=crops)
        with torch.no_grad():
            logits = self.trainer.model(torch.tensor(fused[None], dtype=torch.float32).to(self.trainer.device))
        probs = self.scaler.scale_probabilities(logits) if self.scaler else \
            {t: torch.softmax(l, 1).cpu().numpy() for t, l in logits.items()}
        out = {t: {str(c): float(p) for c, p in zip(self.trainer.label_encoders[t].classes_, probs[t][0])}
               for t in probs}
        return out, labels

    def predict(self, image_path: Union[str, Path]) -> Dict:
        g = self.gate.check(image_path)
        heads, motifs = self._head_probs(image_path)
        p_m = g.p_miniature
        three_way = {s: p_m * heads["school"][s] for s in SCHOOL_LABELS}
        three_way[NONE_LABEL] = 1.0 - p_m
        label = max(three_way, key=three_way.get)

        result = {
            "label": label,
            "probabilities": three_way,
            "p_miniature": p_m,
            "gate": {"knn_similarity": g.knn_similarity, "clip_miniature_prob": g.clip_miniature_prob, "reason": g.reason},
            "school_given_miniature": heads["school"],
            "motifs": motifs,
        }
        if label != NONE_LABEL:
            result["details"] = {t: dict(sorted(heads[t].items(), key=lambda kv: -kv[1])[:3]) for t in DETAIL_HEADS}
        return result
