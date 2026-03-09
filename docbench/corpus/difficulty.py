import os
from pydantic import BaseModel
from PIL import Image, ImageStat

class DifficultyResult(BaseModel):
    score: float
    tier: str
    components: dict[str, float]

class DifficultyScorer:
    def score(self, image_path: str) -> DifficultyResult:
        if not os.path.exists(image_path):
            return DifficultyResult(score=0.1, tier="easy", components={"text_density": 0.1, "table_complexity": 0.1, "scan_quality": 0.1, "layout_novelty": 0.1})
        try:
            with Image.open(image_path) as img:
                img_gray = img.convert("L")
                stat = ImageStat.Stat(img_gray)
                std_dev = stat.stddev[0]
                text_density = min(1.0, std_dev / 128.0)
                scan_quality = 1.0 - min(1.0, std_dev / 255.0)
                table_complexity = 0.5
                layout_novelty = 0.0
                score = (text_density * 0.4) + (table_complexity * 0.3) + (scan_quality * 0.2) + (layout_novelty * 0.1)
        except Exception:
            score = text_density = table_complexity = scan_quality = layout_novelty = 0.5

        tier = self._get_tier(score)
        return DifficultyResult(score=score, tier=tier, components={"text_density": text_density, "table_complexity": table_complexity, "scan_quality": scan_quality, "layout_novelty": layout_novelty})

    def _get_tier(self, score: float) -> str:
        if score <= 0.25: return "easy"
        elif score <= 0.55: return "medium"
        elif score <= 0.80: return "hard"
        else: return "pathological"

    def score_corpus(self, corpus: 'Corpus') -> None:
        for doc in corpus.documents:
            result = self.score(doc.image_path)
            doc.difficulty = result.score
            doc.difficulty_tier = result.tier
        corpus.save()
