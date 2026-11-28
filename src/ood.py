"""
Miniature gate: "is this a Mughal / Rajasthani miniature painting at all?"

The school head is closed-set: given a selfie or a dog photo it still has to pick Mughal or
Rajasthani, and the majority class (Mughal) wins with high confidence. Calibration cannot fix
that; it only calibrates in-distribution images. The gate supplies the third outcome,
"None of them", as a probability:

    P(None)       = 1 - P(miniature)
    P(Mughal)     = P(miniature) * P(Mughal | miniature)       (school head)
    P(Rajasthani) = P(miniature) * P(Rajasthani | miniature)

P(miniature) comes from a logistic regression (run_gate_calibration.py, saved to
models/miniature_gate.json) on two signals:
  1. Nearest-painting similarity: mean cosine similarity of the image's frozen ViT-B/16
     embedding to its 5 nearest training paintings.
  2. CLIP zero-shot: log-odds that "an Indian / Mughal or Rajput miniature painting" describes
     the image better than photos, selfies, other art styles, documents, etc.

Without the calibration file it falls back to the original hard thresholds (similarity >= 0.25
and CLIP probability >= 0.50), reported as P(miniature) of 1 or 0.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.feature_extractor import FrozenVisionBackbone

logger = logging.getLogger(__name__)

MINIATURE_PROMPTS = ["an Indian miniature painting", "a Mughal or Rajput miniature painting"]
OTHER_PROMPTS = [
    "a photograph", "a photo of an animal", "a photo of a person", "a selfie",
    "a close-up photo of a person's face", "a group photo of people", "a landscape photograph",
    "a photo of a building", "a photo of food", "a modern painting", "a European oil painting",
    "an Indian folk painting such as Madhubani or Warli", "a digital illustration",
    "a drawing or sketch", "a screenshot or document", "a page of printed text", "a cartoon",
    "a poster or advertisement", "a microscope or scientific image",
]
CLIP_EPS = 1e-4


@dataclass
class GateResult:
    is_miniature: bool
    p_miniature: float
    knn_similarity: float
    clip_miniature_prob: float
    reason: str


def gate_features(knn: np.ndarray, clip_p: np.ndarray) -> np.ndarray:
    """[similarity, CLIP log-odds] — the inputs of the calibrated gate."""
    c = np.clip(np.asarray(clip_p, dtype=float), CLIP_EPS, 1 - CLIP_EPS)
    return np.column_stack([np.asarray(knn, dtype=float), np.log(c / (1 - c))])


class MiniatureGate:
    def __init__(
        self,
        train_embeddings_file: Union[str, Path] = "data/cache/embeddings_train_vit_b_16.npz",
        clip_dir: Union[str, Path] = "weights/clip",
        calibration_file: Union[str, Path] = "models/miniature_gate.json",
        knn_threshold: float = 0.25,
        clip_threshold: float = 0.50,
        k: int = 5,
        device: Optional[str] = None,
    ):
        import clip  # ultralytics' CLIP package (see requirements.txt)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.knn_threshold = knn_threshold
        self.clip_threshold = clip_threshold
        self.k = k

        train = np.load(train_embeddings_file)["embeddings"].astype(np.float32)
        self.train = train / np.linalg.norm(train, axis=1, keepdims=True)

        self.vit = FrozenVisionBackbone("vit_b_16").to(self.device)
        self.vit_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
        ])

        self.clip_model, self.clip_pre = clip.load("ViT-B/32", download_root=str(clip_dir), device=self.device)
        with torch.no_grad():
            t = self.clip_model.encode_text(clip.tokenize(MINIATURE_PROMPTS + OTHER_PROMPTS).to(self.device)).float()
        self.text = t / t.norm(dim=-1, keepdim=True)

        self.calibration = None
        cal = Path(calibration_file)
        if cal.exists():
            self.calibration = json.load(open(cal, encoding="utf-8"))
        else:
            logger.warning(f"{cal} not found: using hard thresholds (run run_gate_calibration.py)")

    # ---- raw signals -------------------------------------------------------------------------
    def clip_image_embedding(self, img: Image.Image) -> np.ndarray:
        with torch.no_grad():
            c = self.clip_model.encode_image(self.clip_pre(img).unsqueeze(0).to(self.device)).float()
        return (c / c.norm(dim=-1, keepdim=True)).cpu().numpy()[0]

    def clip_miniature_prob(self, clip_emb: np.ndarray) -> np.ndarray:
        """P(miniature prompt) from normalised CLIP image embeddings, shape [N, 512] or [512]."""
        e = torch.tensor(np.atleast_2d(clip_emb), dtype=torch.float32, device=self.device)
        probs = (100 * e @ self.text.T).softmax(-1).cpu().numpy()
        return probs[:, : len(MINIATURE_PROMPTS)].sum(1)

    def knn_similarity(self, vit_emb: np.ndarray, exclude: Optional[np.ndarray] = None) -> np.ndarray:
        """Mean cosine similarity to the k nearest training paintings (rows in `exclude` masked out)."""
        e = np.atleast_2d(vit_emb).astype(np.float32)
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        sims = e @ self.train.T
        if exclude is not None:
            sims = np.where(exclude, -np.inf, sims)
        return np.sort(sims, axis=1)[:, -self.k:].mean(1)

    # ---- probability -------------------------------------------------------------------------
    def probability(self, knn: np.ndarray, clip_p: np.ndarray) -> np.ndarray:
        if self.calibration is None:
            return ((np.asarray(knn) >= self.knn_threshold) & (np.asarray(clip_p) >= self.clip_threshold)).astype(float)
        c = self.calibration
        z = (gate_features(knn, clip_p) - np.array(c["mean"])) / np.array(c["std"])
        return 1.0 / (1.0 + np.exp(-(z @ np.array(c["coef"]) + c["intercept"])))

    def check(self, image: Union[str, Path, Image.Image]) -> GateResult:
        img = (Image.open(image) if not isinstance(image, Image.Image) else image).convert("RGB")
        with torch.no_grad():
            vit_emb = self.vit(self.vit_tf(img).unsqueeze(0).to(self.device)).cpu().numpy()[0]
        knn = float(self.knn_similarity(vit_emb)[0])
        clip_p = float(self.clip_miniature_prob(self.clip_image_embedding(img))[0])
        p = float(self.probability(np.array([knn]), np.array([clip_p]))[0])

        if p >= 0.5:
            reason = "looks like an Indian miniature painting"
        else:
            weak = []
            if knn < self.knn_threshold:
                weak.append(f"unlike any training painting (similarity {knn:.2f})")
            if clip_p < self.clip_threshold:
                weak.append(f"CLIP does not see a miniature painting (p={clip_p:.2f})")
            reason = "; ".join(weak) or "combined evidence too weak"
        return GateResult(p >= 0.5, p, knn, clip_p, reason)
