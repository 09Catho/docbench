from pydantic import BaseModel
from typing import Optional, Any
from docbench.schema import Field, Schema, FieldType, Comparison
from .string_scorer import StringScorer
from .numeric_scorer import NumericScorer
from .date_scorer import DateScorer
from .table_scorer import TableScorer

class FieldScore(BaseModel):
    field_name: str
    predicted: Any
    ground_truth: Any
    score: float
    comparison_used: str
    failure_hint: Optional[str] = None

class DocumentScore(BaseModel):
    document_id: str
    field_scores: list[FieldScore]
    overall_score: float
    is_stable: bool
    run_scores: list[float]

class CompositeScorer:
    def __init__(self):
        self.string_scorer = StringScorer()
        self.numeric_scorer = NumericScorer()
        self.date_scorer = DateScorer()
        self.table_scorer = TableScorer()

    def score_field(self, field: Field, predicted: Any, ground_truth: Any) -> FieldScore:
        if field.comparison == Comparison.EXACT:
            score = self.string_scorer.score_exact(str(predicted), str(ground_truth))
        elif field.comparison == Comparison.SEMANTIC:
            score = self.string_scorer.score(str(predicted), str(ground_truth), field.tolerance)
        elif field.comparison == Comparison.NUMERIC:
            score = self.numeric_scorer.score(predicted, ground_truth, field.tolerance)
        elif field.comparison == Comparison.CELL_F1:
            score = self.table_scorer.score(predicted if isinstance(predicted, list) else [], ground_truth if isinstance(ground_truth, list) else [], field.row_order_sensitive)
        else:
            score = 1.0 if predicted == ground_truth else 0.0

        failure_hint = None
        if score < 1.0 and (predicted is None or predicted == ""):
            failure_hint = "TRUNCATION"

        return FieldScore(field_name="", predicted=predicted, ground_truth=ground_truth, score=score, comparison_used=field.comparison.value, failure_hint=failure_hint)

    def score_document(self, document_id: str, schema: Schema, predicted_output: dict, ground_truth: dict) -> DocumentScore:
        field_scores = []
        total_weight = 0.0
        weighted_score = 0.0

        for field_name, field in schema.fields.items():
            gt_val = ground_truth.get(field_name)
            pred_val = predicted_output.get(field_name)

            f_score = self.score_field(field, pred_val, gt_val)
            f_score.field_name = field_name
            field_scores.append(f_score)

            weighted_score += f_score.score * field.weight
            total_weight += field.weight

        overall_score = weighted_score / total_weight if total_weight > 0 else 0.0
        return DocumentScore(document_id=document_id, field_scores=field_scores, overall_score=overall_score, is_stable=True, run_scores=[])
