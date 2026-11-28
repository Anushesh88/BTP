# Miniature Gate ("None of them")

> P(miniature) is a logistic regression on two signals: mean ViT similarity to the 5 nearest training paintings, and CLIP's log-odds for "miniature painting" against photos, selfies, other art styles and documents. The prediction is P(Mughal) = P(miniature)·P(Mughal | miniature), P(Rajasthani) likewise, and P(None of them) = 1 − P(miniature).

## Held-out error rates

- **Paintings accepted**: 100.0% of 169 val + test paintings (lowest P(miniature) 0.745).
- **Non-miniature images rejected**: 99.4% of 162 images (5-fold cross-validated, highest P(miniature) 0.627).

| source | n | rejected | max_p |
| --- | --- | --- | --- |
| Web | 35 | 100% | 0.015 |
| negatives | 107 | 99% | 0.627 |
| skimage | 20 | 100% | 0.040 |

## Limits

- 162 negative images (107 from `data/negatives/`). The error rates above are only as good as this set. Highest-scoring negatives (see the CSV) are the hard cases: ornate costumes, puppets, gilded temple interiors and other richly decorated scenes look like miniatures to both signals. Add more such images to `data/negatives/` and rerun `python run_gate_calibration.py`.
- Other miniature schools (Pahari, Deccan, Persian) look like miniatures and will pass the gate; the school head then has to call them Mughal or Rajasthani. The dataset has one Pahari painting, too few to learn a separate class.

Per-image scores: [`miniature_gate_negatives.csv`](miniature_gate_negatives.csv). Model: `models/miniature_gate.json`.
