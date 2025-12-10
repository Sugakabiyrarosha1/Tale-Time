# audiobook/emotion_predictor.py
"""
GoEmotions predictor using roberta-base, mapped to your 8 UI sliders:
  ["Happy","Angry","Sad","Fear","Hate","Low","Surprise","Neutral"]
"""

from __future__ import annotations
import os
from typing import Dict
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

UI8 = ["Happy","Angry","Sad","Fear","Hate","Low","Surprise","Neutral"]

GOEMO = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion",
    "curiosity","desire","disappointment","disapproval","disgust","embarrassment",
    "excitement","fear","gratitude","grief","joy","love","nervousness","optimism",
    "pride","realization","relief","remorse","sadness","surprise","neutral"
]

COLLAPSE: Dict[str, Dict[str, float]] = {
    "admiration":{"Happy":0.7,"Neutral":0.3},
    "amusement":{"Happy":0.8,"Surprise":0.2},
    "approval":{"Happy":0.7,"Neutral":0.3},
    "caring":{"Happy":0.6,"Low":0.2,"Neutral":0.2},
    "desire":{"Happy":0.9,"Surprise":0.1},
    "excitement":{"Happy":0.8,"Surprise":0.2},
    "gratitude":{"Happy":0.8,"Neutral":0.2},
    "joy":{"Happy":1.0},
    "love":{"Happy":0.9,"Low":0.1},
    "optimism":{"Happy":0.7,"Neutral":0.3},
    "pride":{"Happy":0.8,"Neutral":0.2},
    "relief":{"Happy":0.5,"Neutral":0.5},
    "anger":{"Angry":1.0},
    "annoyance":{"Angry":0.8,"Low":0.2},
    "disapproval":{"Angry":0.7,"Neutral":0.3},
    "sadness":{"Sad":1.0},
    "disappointment":{"Sad":0.8,"Low":0.2},
    "grief":{"Sad":0.9,"Low":0.1},
    "remorse":{"Sad":0.8,"Low":0.2},
    "embarrassment":{"Sad":0.7,"Low":0.3},
    "fear":{"Fear":1.0},
    "nervousness":{"Fear":0.7,"Low":0.3},
    "disgust":{"Hate":1.0},
    "surprise":{"Surprise":1.0},
    "confusion":{"Surprise":0.6,"Neutral":0.4},
    "realization":{"Surprise":0.6,"Neutral":0.4},
    "curiosity":{"Surprise":0.5,"Neutral":0.5},
    "neutral":{"Neutral":1.0},
}

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / np.clip(e.sum(), 1e-12, None)

def _collapse_goemo_to_ui8(probs28: np.ndarray) -> Dict[str, float]:
    out = {k:0.0 for k in UI8}
    for i, lbl in enumerate(GOEMO):
        p = float(probs28[i])
        weights = COLLAPSE.get(lbl, {"Neutral":1.0})
        wsum = sum(weights.values()) or 1.0
        for ui8, w in weights.items():
            out[ui8] += p * float(w)
        if wsum < 1.0:
            out["Neutral"] += p * (1.0 - wsum)
    total = sum(out.values()) or 1.0
    out = {k: v/total for k,v in out.items()}
    if out["Neutral"] > 0.45 and out["Low"] < 0.1:
        shift = min(0.15, out["Neutral"] * 0.25)
        out["Neutral"] -= shift
        out["Low"] += shift
    total = sum(out.values()) or 1.0
    return {k: v/total for k,v in out.items()}

class GoEmotionsPredictor:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or os.environ.get("EMO_GOEMO_MODEL", "SamLowe/roberta-base-go_emotions")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device).eval()

    def predict(self, text: str) -> Dict[str, object]:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits.squeeze(0).detach().cpu().numpy()
        probs28 = _softmax(logits)
        ui8 = _collapse_goemo_to_ui8(probs28)
        emo28_label = GOEMO[int(probs28.argmax())]
        emo8_label = max(ui8.items(), key=lambda kv: kv[1])[0]
        return {
            "emo28_label": emo28_label,
            "emo28_probs": {GOEMO[i]: float(probs28[i]) for i in range(len(GOEMO))},
            "emo8_label":  emo8_label,
            "emo8_probs":  ui8,
            "emo8_sliders": ui8
        }
