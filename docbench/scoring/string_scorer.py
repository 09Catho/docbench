import re
from typing import Optional
from sentence_transformers import SentenceTransformer

class StringScorer:
    _model: Optional[SentenceTransformer] = None

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        if cls._model is None:
            cls._model = SentenceTransformer('all-MiniLM-L6-v2')
        return cls._model

    def normalize(self, text: str) -> str:
        if text is None: return ""
        text = str(text).strip()
        text = re.sub(r'\s+', ' ', text).lower()
        suffixes = [r'\binc\.?\b', r'\bincorporated\b', r'\bllc\.?\b', r'\bltd\.?\b', r'\blimited\b', r'\bcorp\.?\b', r'\bcorporation\b']
        for suffix in suffixes:
            text = re.sub(suffix, '', text)
        text = text.strip()
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def score_exact(self, predicted: str, ground_truth: str) -> float:
        return 1.0 if self.normalize(predicted) == self.normalize(ground_truth) else 0.0

    def score(self, predicted: str, ground_truth: str, tolerance: float = 0.85) -> float:
        if not ground_truth and not predicted: return 1.0
        if not ground_truth or not predicted: return 0.0

        norm_pred = self.normalize(predicted)
        norm_gt = self.normalize(ground_truth)
        if norm_pred == norm_gt: return 1.0

        model = self.get_model()
        embeddings = model.encode([norm_pred, norm_gt])
        sim = model.similarity(embeddings[0], embeddings[1]).item()

        if sim >= tolerance: return 1.0
        return max(0.0, float(sim))
