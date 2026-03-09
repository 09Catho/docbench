import pytest
from docbench.ground_truth import GroundTruthAuditor, AuditReport, PotentialError
from docbench.scoring import DocumentScore, FieldScore
from docbench.corpus import Corpus

def test_stable_correct_pipeline_flags_wrong_gt(tmpdir):
    c = Corpus(str(tmpdir))
    auditor = GroundTruthAuditor()
    fs1 = FieldScore(field_name="vendor_name", predicted="Apple Inc.", ground_truth="Banana Inc.", score=0.1, comparison_used="semantic", failure_hint=None)
    doc_score = DocumentScore(document_id="doc1", field_scores=[fs1], overall_score=0.1, is_stable=True, run_scores=[0.1, 0.1, 0.1])
    report = auditor.audit(c, [doc_score])
    assert len(report.potential_errors) == 1
    assert report.potential_errors[0].field_name == "vendor_name"
    assert "vendor_name" in report.fields_most_affected

def test_unstable_pipeline_not_flagged_as_gt_error(tmpdir):
    c = Corpus(str(tmpdir))
    auditor = GroundTruthAuditor()
    fs1 = FieldScore(field_name="vendor_name", predicted="Apple Inc.", ground_truth="Banana Inc.", score=0.1, comparison_used="semantic", failure_hint=None)
    doc_score = DocumentScore(document_id="doc1", field_scores=[fs1], overall_score=0.1, is_stable=False, run_scores=[0.1, 0.9, 0.5])
    report = auditor.audit(c, [doc_score])
    assert len(report.potential_errors) == 0
