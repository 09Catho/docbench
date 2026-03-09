from pydantic import BaseModel
from typing import Optional, Any
import json
import os

class CorpusDocument(BaseModel):
    id: str
    image_path: str
    ground_truth: dict
    difficulty: Optional[float] = None
    difficulty_tier: Optional[str] = None
    layout_cluster: Optional[int] = None
    labeler_confidence: float = 1.0
    flags: list[str] = []

class CorpusStats(BaseModel):
    total_documents: int
    by_tier: dict[str, int]
    layout_families: int
    low_confidence_count: int
    ood_flagged_count: int
    coverage_warning: Optional[str] = None

class Corpus:
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir
        self.jsonl_path = os.path.join(corpus_dir, "corpus.jsonl")
        self.documents: list[CorpusDocument] = []
        self._load()

    def _load(self):
        if not os.path.exists(self.jsonl_path): return
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    doc_dict = json.loads(line)
                    if not os.path.isabs(doc_dict["image_path"]):
                        doc_dict["image_path"] = os.path.join(self.corpus_dir, doc_dict["image_path"])
                    self.documents.append(CorpusDocument(**doc_dict))

    def load(self) -> list[CorpusDocument]: return self.documents

    def add_document(self, doc: CorpusDocument) -> None:
        self.documents.append(doc)
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.jsonl_path), exist_ok=True)
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            for doc in self.documents:
                doc_dict = doc.model_dump()
                if doc_dict["image_path"].startswith(self.corpus_dir):
                    doc_dict["image_path"] = os.path.relpath(doc_dict["image_path"], self.corpus_dir)
                f.write(json.dumps(doc_dict) + "\n")

    def get_by_tier(self, tier: str) -> list[CorpusDocument]:
        return [doc for doc in self.documents if doc.difficulty_tier == tier]

    def get_flagged(self, flag: str) -> list[CorpusDocument]:
        return [doc for doc in self.documents if flag in doc.flags]

    def stats(self) -> CorpusStats:
        tiers = {"easy": 0, "medium": 0, "hard": 0, "pathological": 0}
        families = set()
        low_conf = ood = 0
        for doc in self.documents:
            if doc.difficulty_tier in tiers: tiers[doc.difficulty_tier] += 1
            if doc.layout_cluster is not None: families.add(doc.layout_cluster)
            if doc.labeler_confidence < 0.8: low_conf += 1
            if "ood" in doc.flags: ood += 1
        return CorpusStats(total_documents=len(self.documents), by_tier=tiers, layout_families=len(families), low_confidence_count=low_conf, ood_flagged_count=ood)
