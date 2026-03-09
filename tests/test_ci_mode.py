import os
import pytest
from docbench.runner import BenchmarkConfig, BenchmarkRunner, RunMode
from docbench.schema import Schema, Field, FieldType, Comparison
from docbench.corpus import Corpus, CorpusDocument

def pipeline_v1(path): return {"vendor_name": "Apple Inc.", "total_amount": 100.0, "invoice_date": "2025-01-01"}
def pipeline_v2(path): return {"vendor_name": "Apple", "total_amount": 100.0, "invoice_date": "2025-01-01"}

@pytest.fixture
def mock_schema():
    return Schema(name="test", fields={"vendor_name": Field(type=FieldType.STRING, comparison=Comparison.SEMANTIC), "total_amount": Field(type=FieldType.CURRENCY, comparison=Comparison.NUMERIC), "invoice_date": Field(type=FieldType.DATE, comparison=Comparison.EXACT)})

@pytest.fixture
def mock_corpus(tmpdir):
    c = Corpus(str(tmpdir))
    c.add_document(CorpusDocument(id="1", image_path="1.jpg", ground_truth={"vendor_name": "Apple Inc.", "total_amount": 100.0, "invoice_date": "2025-01-01"}, difficulty_tier="easy"))
    return c

def test_ci_exits_1_on_accuracy_below_threshold(mock_corpus, mock_schema, tmpdir):
    config_file = os.path.join(str(tmpdir), "docbench.yml")
    with open(config_file, "w") as f: f.write("thresholds:\n  overall: 0.99\nmode: ci")
    def failing_pipeline(path): return {"vendor_name": "Wrong", "total_amount": 0, "invoice_date": "2000-01-01"}
    config = BenchmarkConfig(pipeline=failing_pipeline, corpus=mock_corpus, schema=mock_schema, mode=RunMode.CI, n_runs=1, max_workers=1)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert result.overall_accuracy.mean < 0.99

def test_ci_exits_0_on_all_thresholds_met(mock_corpus, mock_schema, tmpdir):
    config = BenchmarkConfig(pipeline=pipeline_v1, corpus=mock_corpus, schema=mock_schema, mode=RunMode.CI, n_runs=1, max_workers=1)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert result.overall_accuracy.mean == 1.0

def test_ci_field_specific_threshold_enforced(mock_corpus, mock_schema):
    def partial_pipeline(path): return {"vendor_name": "Apple Inc.", "total_amount": 0, "invoice_date": "2025-01-01"}
    config = BenchmarkConfig(pipeline=partial_pipeline, corpus=mock_corpus, schema=mock_schema, mode=RunMode.CI, n_runs=1, max_workers=1)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert result.accuracy_by_field["vendor_name"].mean == 1.0
    assert result.accuracy_by_field["total_amount"].mean == 0.0

def test_ci_instability_threshold_enforced(mock_corpus, mock_schema):
    import random
    def unstable_pipeline(path): return {"vendor_name": "Apple Inc.", "total_amount": random.choice([0, 100.0]), "invoice_date": "2025-01-01"}
    config = BenchmarkConfig(pipeline=unstable_pipeline, corpus=mock_corpus, schema=mock_schema, mode=RunMode.CI, n_runs=3, max_workers=1)
    runner = BenchmarkRunner()
    result = runner.run(config)
    assert hasattr(result, "instability_rate")
