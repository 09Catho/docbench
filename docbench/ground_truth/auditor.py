from pydantic import BaseModel
from typing import List, Optional
from docbench.corpus import Corpus
from docbench.scoring import DocumentScore

class PotentialError(BaseModel):
    document_id: str
    field_name: str
    reason: str

class AuditReport(BaseModel):
    potential_errors: List[PotentialError]
    error_rate_estimate: float
    fields_most_affected: List[str]
    recommendation: str

class GroundTruthAuditor:
    def audit(self, corpus: Corpus, scores: List[DocumentScore]) -> AuditReport:
        potential_errors = []
        field_error_counts = {}

        for doc_score in scores:
            if doc_score.overall_score < 0.8 and doc_score.is_stable:
                for f_score in doc_score.field_scores:
                    if f_score.score < 0.7:
                        reason = f"Stable pipeline output consistently disagrees with ground truth for field '{f_score.field_name}'"
                        err = PotentialError(document_id=doc_score.document_id, field_name=f_score.field_name, reason=reason)
                        potential_errors.append(err)

                        if f_score.field_name not in field_error_counts: field_error_counts[f_score.field_name] = 0
                        field_error_counts[f_score.field_name] += 1

        total_fields_scored = sum(len(d.field_scores) for d in scores)
        error_rate = len(potential_errors) / total_fields_scored if total_fields_scored > 0 else 0.0
        affected_fields = sorted(field_error_counts.keys(), key=lambda k: field_error_counts[k], reverse=True)[:3]

        recommendation = "No errors detected."
        if potential_errors: recommendation = f"Review the {len(potential_errors)} flagged fields. If the pipeline is correct, update your ground truth corpus."

        return AuditReport(potential_errors=potential_errors, error_rate_estimate=error_rate, fields_most_affected=affected_fields, recommendation=recommendation)
