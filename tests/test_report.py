import os
import pytest
from docbench.runner import BenchmarkResult, RunMode
from docbench.corpus import CoverageReport
from docbench.ground_truth import AuditReport
from docbench.scoring import ConfidenceResult
from docbench.report import ReportGenerator

def test_json_output_schema_valid(tmpdir):
    result = BenchmarkResult(
        run_id="123",
        timestamp="2025-01-01T00:00:00Z",
        config_hash="abc",
        document_scores=[],
        failure_taxonomy={},
        ground_truth_audit=AuditReport(potential_errors=[], error_rate_estimate=0.0, fields_most_affected=[], recommendation=""),
        overall_accuracy=ConfidenceResult(mean=1.0, std=0.0, ci_lower=1.0, ci_upper=1.0, is_stable=True, run_scores=[1.0]),
        accuracy_by_tier={"easy": ConfidenceResult(mean=1.0, std=0.0, ci_lower=1.0, ci_upper=1.0, is_stable=True, run_scores=[1.0])},
        accuracy_by_field={},
        instability_rate=0.0,
        stable_accuracy=1.0,
        unstable_accuracy=0.0,
        corpus_coverage=CoverageReport(layout_families=1, documents_per_family={1:1}, sparse_families=[], coverage_score=1.0, warning=None),
        total_pipeline_calls=1,
        total_duration_seconds=1.0,
        avg_duration_per_document=1.0
    )
    generator = ReportGenerator(str(tmpdir))
    json_path, html_path = generator.generate(result)
    assert os.path.exists(json_path)
    assert os.path.exists(html_path)
