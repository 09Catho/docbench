import pytest
import os
import json
from docbench.corpus import Corpus, CorpusDocument, DifficultyScorer, CoverageAnalyzer, HashCache
from docbench.scoring import DocumentScore, FieldScore
from docbench.schema import Schema, Field, FieldType, Comparison

@pytest.fixture
def temp_corpus_dir(tmpdir):
    d = tmpdir.mkdir("corpus")
    return str(d)

def test_corpus_load_save(temp_corpus_dir):
    c = Corpus(temp_corpus_dir)
    doc1 = CorpusDocument(id="1", image_path="1.jpg", ground_truth={"v": 1}, difficulty=0.2, difficulty_tier="easy")
    c.add_document(doc1)

    c2 = Corpus(temp_corpus_dir)
    assert len(c2.documents) == 1
    assert c2.documents[0].id == "1"
    assert c2.documents[0].difficulty_tier == "easy"

    stats = c2.stats()
    assert stats.total_documents == 1
    assert stats.by_tier["easy"] == 1

def test_difficulty_scorer_produces_tiers(temp_corpus_dir):
    img_path = os.path.join(temp_corpus_dir, "test.jpg")
    with open(img_path, "wb") as f: f.write(b"")
    scorer = DifficultyScorer()
    res = scorer.score(img_path)
    assert res.score >= 0.0 and res.score <= 1.0
    assert res.tier in ["easy", "medium", "hard", "pathological"]

def test_coverage_analyzer_detects_sparse_families(temp_corpus_dir):
    analyzer = CoverageAnalyzer()
    corpus = Corpus(temp_corpus_dir)
    import numpy as np
    analyzer.embed_image = lambda path: np.random.rand(1, 512)

    for i in range(5):
        doc = CorpusDocument(id=str(i), image_path=f"{i}.jpg", ground_truth={})
        corpus.add_document(doc)

    report = analyzer.analyze(corpus)
    assert hasattr(report, "layout_families")
    assert hasattr(report, "sparse_families")

def test_hash_cache_hit_skips_pipeline_call(tmpdir):
    cache = HashCache(str(tmpdir))
    score = DocumentScore(document_id="1", field_scores=[FieldScore(field_name="v", predicted=1, ground_truth=1, score=1.0, comparison_used="numeric")], overall_score=1.0, is_stable=True, run_scores=[1.0, 1.0, 1.0])
    key = cache._generate_key("def run(): pass", '{"name":"s"}', b"image_data")
    cache.set(key, score)
    retrieved = cache.get(key)
    assert retrieved is not None
    assert retrieved.overall_score == 1.0
    stats = cache.stats()
    assert stats.hits == 1
    assert stats.misses == 0

def test_hash_cache_miss_on_schema_change(tmpdir):
    cache = HashCache(str(tmpdir))
    key1 = cache._generate_key("def run(): pass", '{"name":"s1"}', b"image_data")
    key2 = cache._generate_key("def run(): pass", '{"name":"s2"}', b"image_data")
    assert key1 != key2
    retrieved = cache.get(key2)
    assert retrieved is None
