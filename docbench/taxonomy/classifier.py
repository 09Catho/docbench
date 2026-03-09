import os
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from typing import Optional

from .categories import FailureCategory
from docbench.scoring import FieldScore, DocumentScore
from docbench.corpus import DifficultyResult

class FailureTaxonomyClassifier:
    def __init__(self, model_dir: str = "data/failure_taxonomy"):
        self.model_dir = model_dir
        self.model = None
        self._load_or_train_model()

    def _load_or_train_model(self):
        train_file = os.path.join(self.model_dir, "train.jsonl")
        if not os.path.exists(train_file): return

        try:
            X = []
            y = []
            with open(train_file, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    data = json.loads(line)
                    features = data["features"]
                    X.append([features.get("semantic_distance", 1.0), features.get("edit_distance", 1.0), float(features.get("predicted_in_doc", False)), float(features.get("truth_in_doc", True)), features.get("document_difficulty", 0.5), features.get("field_type_encoded", 0), float(features.get("is_missing", False)), features.get("document_page_count", 1)])
                    y.append(data["category"])

            if X and y:
                self.model = RandomForestClassifier(n_estimators=100, random_state=42)
                self.model.fit(X, y)
        except Exception: self.model = None

    def _extract_features(self, field_score: FieldScore, document_path: str, difficulty: Optional[DifficultyResult]) -> dict:
        pred_str = str(field_score.predicted) if field_score.predicted is not None else ""
        gt_str = str(field_score.ground_truth) if field_score.ground_truth is not None else ""

        if len(pred_str) == 0 and len(gt_str) == 0: edit_distance = 0.0
        elif len(pred_str) == 0 or len(gt_str) == 0: edit_distance = 1.0
        else: edit_distance = 1.0 - field_score.score

        predicted_in_doc = True if field_score.predicted else False
        truth_in_doc = True

        if field_score.failure_hint == "TRUNCATION" or field_score.predicted is None or field_score.predicted == "":
            is_missing = True
            predicted_in_doc = False
        else: is_missing = False

        if not is_missing and field_score.score < 0.5: predicted_in_doc = False

        diff_score = difficulty.score if difficulty else 0.5
        scan_qual = difficulty.components.get("scan_quality", 0.5) if difficulty else 0.5
        layout_nov = difficulty.components.get("layout_novelty", 0.0) if difficulty else 0.0

        return {"semantic_distance": 1.0 - field_score.score, "edit_distance": edit_distance, "predicted_in_doc": predicted_in_doc, "truth_in_doc": truth_in_doc, "document_difficulty": diff_score, "scan_quality": scan_qual, "layout_novelty": layout_nov, "field_type_encoded": 0, "is_missing": is_missing, "document_page_count": 1}

    def classify(self, field_score: FieldScore, document_path: str, difficulty: Optional[DifficultyResult]) -> FailureCategory:
        if field_score.score == 1.0: return FailureCategory.HALLUCINATION
        features = self._extract_features(field_score, document_path, difficulty)

        if self.model:
            try:
                X = [[features["semantic_distance"], features["edit_distance"], float(features["predicted_in_doc"]), float(features["truth_in_doc"]), features["document_difficulty"], features["field_type_encoded"], float(features["is_missing"]), features["document_page_count"]]]
                return FailureCategory(self.model.predict(X)[0])
            except Exception: pass

        if features["is_missing"]: return FailureCategory.TRUNCATION
        if not features["predicted_in_doc"] and features["truth_in_doc"]: return FailureCategory.HALLUCINATION
        if features["predicted_in_doc"] and features["truth_in_doc"]: return FailureCategory.LAYOUT_CONFUSION
        if features["edit_distance"] < 0.3 and features["scan_quality"] > 0.7: return FailureCategory.OCR_DEGRADATION
        if features["layout_novelty"] > 0.7: return FailureCategory.SCHEMA_DRIFT
        return FailureCategory.HALLUCINATION

    def classify_document(self, document_score: DocumentScore, document_path: str, difficulty: Optional[DifficultyResult]) -> dict[str, FailureCategory]:
        results = {}
        for fs in document_score.field_scores:
            if fs.score < 1.0: results[fs.field_name] = self.classify(fs, document_path, difficulty)
        return results
