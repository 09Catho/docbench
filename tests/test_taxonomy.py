import pytest
from docbench.scoring import FieldScore
from docbench.corpus import DifficultyResult
from docbench.taxonomy import FailureTaxonomyClassifier, FailureCategory

def test_classifier_detects_hallucination():
    classifier = FailureTaxonomyClassifier()
    fs = FieldScore(field_name="test", predicted="MadeUpValue", ground_truth="RealValue", score=0.0, comparison_used="semantic", failure_hint=None)
    diff = DifficultyResult(score=0.5, tier="medium", components={"scan_quality": 0.5, "layout_novelty": 0.0})
    cat = classifier.classify(fs, "doc.jpg", diff)
    assert cat == FailureCategory.HALLUCINATION

def test_classifier_detects_layout_confusion():
    classifier = FailureTaxonomyClassifier()
    fs = FieldScore(field_name="test", predicted="RealValueInWrongBox", ground_truth="RealValue", score=0.5, comparison_used="semantic", failure_hint=None)
    diff = DifficultyResult(score=0.5, tier="medium", components={"scan_quality": 0.5, "layout_novelty": 0.0})
    cat = classifier.classify(fs, "doc.jpg", diff)
    assert cat == FailureCategory.LAYOUT_CONFUSION

def test_rule_based_fallback_works_without_model():
    classifier = FailureTaxonomyClassifier(model_dir="nonexistent")
    fs_trunc = FieldScore(field_name="test", predicted=None, ground_truth="RealValue", score=0.0, comparison_used="exact", failure_hint="TRUNCATION")
    diff = DifficultyResult(score=0.5, tier="medium", components={})
    assert classifier.classify(fs_trunc, "doc.jpg", diff) == FailureCategory.TRUNCATION
