import pytest
import os
import time
from docbench.schema import Schema, Field, FieldType, Comparison
from docbench.corpus import Corpus, CorpusDocument
from docbench.runner import BenchmarkRunner, BenchmarkConfig, RunMode, PipelineExecutor

@pytest.fixture
def mock_corpus(tmpdir):
    c = Corpus(str(tmpdir))
    for i in range(5):
        doc = CorpusDocument(id=str(i), image_path=f"{i}.jpg", ground_truth={"v": 1}, difficulty_tier="easy")
        c.add_document(doc)
    return c

@pytest.fixture
def mock_schema():
    return Schema(name="test", fields={"v": Field(type=FieldType.NUMBER, comparison=Comparison.NUMERIC)})

def test_runner_handles_pipeline_exception_gracefully(mock_corpus, mock_schema):
    def failing_pipeline(path): raise ValueError("Simulated failure")
    config = BenchmarkConfig(pipeline=failing_pipeline, corpus=mock_corpus, schema=mock_schema, mode=RunMode.FULL, n_runs=1, max_workers=1)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert len(result.document_scores) == 5
    for score in result.document_scores: assert score.overall_score == 0.0

def test_runner_handles_pipeline_timeout(mock_corpus, mock_schema):
    def slow_pipeline(path):
        time.sleep(2)
        return {"v": 1}
    config = BenchmarkConfig(pipeline=slow_pipeline, corpus=mock_corpus, schema=mock_schema, mode=RunMode.FULL, n_runs=1, max_workers=1, timeout_seconds=1)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert len(result.document_scores) == 5
    for score in result.document_scores: assert score.overall_score == 0.0

def test_ci_mode_uses_cache(mock_corpus, mock_schema):
    def mock_pipeline(path): return {"v": 1}
    config = BenchmarkConfig(pipeline=mock_pipeline, corpus=mock_corpus, schema=mock_schema, mode=RunMode.CI, n_runs=1, max_workers=1)
    runner = BenchmarkRunner()
    res1 = runner.run(config)
    res2 = runner.run(config)
    assert len(res2.document_scores) == 5

def test_fast_mode_selects_representative_subset(mock_corpus, mock_schema):
    def mock_pipeline(path): return {"v": 1}
    c = Corpus(mock_corpus.corpus_dir)
    for i in range(100):
        c.add_document(CorpusDocument(id=f"big_{i}", image_path=f"b_{i}.jpg", ground_truth={}, difficulty_tier="easy"))
        c.add_document(CorpusDocument(id=f"med_{i}", image_path=f"m_{i}.jpg", ground_truth={}, difficulty_tier="medium"))

    config = BenchmarkConfig(pipeline=mock_pipeline, corpus=c, schema=mock_schema, mode=RunMode.FAST, n_runs=1, max_workers=1)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert len(result.document_scores) <= 35

def test_full_run_produces_complete_result(mock_corpus, mock_schema):
    def mock_pipeline(path): return {"v": 1}
    config = BenchmarkConfig(pipeline=mock_pipeline, corpus=mock_corpus, schema=mock_schema, mode=RunMode.FULL, n_runs=3, max_workers=2)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert result.overall_accuracy.mean == 1.0
    assert result.overall_accuracy.is_stable is True
    assert result.instability_rate == 0.0
    assert "v" in result.accuracy_by_field
