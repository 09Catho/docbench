import pytest
from docbench.schema import Schema, Field, FieldType, Comparison
from docbench.scoring import StringScorer, NumericScorer, DateScorer, TableScorer, ConfidenceResult, compute_confidence, CompositeScorer
import numpy as np

def test_string_scorer_semantic_similarity():
    scorer = StringScorer()
    score = scorer.score("The quick brown fox", "A fast brown fox", tolerance=0.7)
    assert score > 0.7

def test_string_scorer_company_name_normalization():
    scorer = StringScorer()
    assert scorer.score("Apple Inc.", "Apple Incorporated") == 1.0

def test_currency_scorer_format_variants():
    scorer = NumericScorer()
    assert scorer.score("$1,234.00", "1234") == 1.0
    assert scorer.score("1,234", "USD 1,234") == 1.0
    assert scorer.score("1.234,00", "1234") == 1.0
    assert scorer.score("1234.5", "1234.50") == 1.0

def test_date_scorer_format_variants():
    scorer = DateScorer()
    assert scorer.score("01/03/25", "2025-01-03") == 1.0
    assert scorer.score("Jan 3, 2025", "2025-01-03") == 1.0
    assert scorer.score("January 3rd 2025", "2025-01-03") == 1.0

def test_table_scorer_row_order_insensitive():
    scorer = TableScorer()
    pred = [{"item": "B", "qty": "2"}, {"item": "A", "qty": "1"}]
    gt = [{"item": "A", "qty": "1"}, {"item": "B", "qty": "2"}]
    assert scorer.score(pred, gt, row_order_sensitive=False) == 1.0

def test_table_scorer_partial_credit():
    scorer = TableScorer()
    pred = [{"item": "A", "qty": "1"}]
    gt = [{"item": "A", "qty": "2"}]
    score = scorer.score(pred, gt, row_order_sensitive=False)
    assert 0.0 < score < 1.0

def test_confidence_interval_stable_pipeline():
    scores = [0.95, 0.96, 0.94]
    result = compute_confidence(scores)
    assert result.is_stable is True
    assert result.mean == np.mean(scores)
    assert result.ci_lower < result.mean < result.ci_upper

def test_confidence_interval_unstable_pipeline():
    scores = [0.95, 0.50, 0.94]
    result = compute_confidence(scores)
    assert result.is_stable is False
