import numpy as np
import open_clip
import torch
from PIL import Image
from pydantic import BaseModel
from typing import Optional, List
from docbench.corpus.corpus import Corpus
from sklearn.cluster import HDBSCAN

class CoverageReport(BaseModel):
    layout_families: int
    documents_per_family: dict[int, int]
    sparse_families: list[int]
    coverage_score: float
    warning: Optional[str] = None

class CoverageAnalyzer:
    def __init__(self):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
        self.model.eval()

    def embed_image(self, image_path: str) -> np.ndarray:
        try:
            image = Image.open(image_path).convert("RGB")
            image = self.preprocess(image).unsqueeze(0)
            with torch.no_grad():
                features = self.model.encode_image(image)
                features /= features.norm(dim=-1, keepdim=True)
            return features.cpu().numpy()
        except Exception as e:
            return np.zeros((1, 512))

    def embed_corpus(self, corpus: Corpus) -> np.ndarray:
        return np.array([self.embed_image(doc.image_path)[0] for doc in corpus.documents])

    def analyze(self, corpus: Corpus) -> CoverageReport:
        if not corpus.documents: return CoverageReport(layout_families=0, documents_per_family={}, sparse_families=[], coverage_score=0.0)

        embeddings = self.embed_corpus(corpus)
        if len(embeddings) > 2:
            clusterer = HDBSCAN(min_cluster_size=min(3, len(embeddings)))
            labels = clusterer.fit_predict(embeddings)
        else:
            labels = np.array([0] * len(embeddings))

        family_counts = {}
        for idx, doc in enumerate(corpus.documents):
            cluster_id = int(labels[idx])
            doc.layout_cluster = cluster_id
            family_counts[cluster_id] = family_counts.get(cluster_id, 0) + 1

        sparse = [k for k, v in family_counts.items() if v < 3]
        coverage_score = 1.0 - (len(sparse) / max(1, len(family_counts)))
        warning = f"{len(sparse)} layout families have < 3 examples" if sparse else None

        if len(embeddings) > 0:
            centroid = np.mean(embeddings, axis=0)
            for idx, doc in enumerate(corpus.documents):
                dist = np.linalg.norm(embeddings[idx] - centroid)
                if not hasattr(doc, 'difficulty') or doc.difficulty is None: doc.difficulty = 0.0
                novelty = float(min(1.0, dist))
                doc.difficulty = min(1.0, doc.difficulty + novelty * 0.1)

        corpus.save()
        return CoverageReport(layout_families=len(family_counts), documents_per_family=family_counts, sparse_families=sparse, coverage_score=coverage_score, warning=warning)

    def flag_ood(self, corpus: Corpus, new_documents: list[str]) -> list[str]:
        if not corpus.documents: return new_documents
        corpus_emb = self.embed_corpus(corpus)
        centroid = np.mean(corpus_emb, axis=0)
        max_dist = np.max([np.linalg.norm(e - centroid) for e in corpus_emb])

        ood = []
        for doc_path in new_documents:
            emb = self.embed_image(doc_path)[0]
            if np.linalg.norm(emb - centroid) > max_dist * 1.5: ood.append(doc_path)
        return ood
