import numpy as np
from typing import Any, List, Dict
from scipy.optimize import linear_sum_assignment
from .string_scorer import StringScorer
from .numeric_scorer import NumericScorer
from docbench.schema.field_types import FieldType

class TableScorer:
    def __init__(self):
        self.string_scorer = StringScorer()
        self.numeric_scorer = NumericScorer()

    def score_cell(self, predicted_val: Any, gt_val: Any, field_type: FieldType = FieldType.STRING) -> float:
        if field_type in (FieldType.NUMBER, FieldType.CURRENCY):
            return self.numeric_scorer.score(predicted_val, gt_val)
        return self.string_scorer.score_exact(str(predicted_val), str(gt_val))

    def align_rows(self, predicted: list[dict], ground_truth: list[dict]) -> list[tuple[int, int]]:
        if not predicted or not ground_truth: return []
        cost_matrix = np.zeros((len(predicted), len(ground_truth)))
        for i, p_row in enumerate(predicted):
            for j, gt_row in enumerate(ground_truth):
                cost = 0.0
                for key in gt_row.keys():
                    cost += 1.0 - self.score_cell(p_row.get(key, ""), gt_row.get(key, ""))
                cost_matrix[i, j] = cost / len(gt_row.keys()) if gt_row.keys() else 1.0
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        return list(zip(row_ind, col_ind))

    def score(self, predicted: list[dict], ground_truth: list[dict], row_order_sensitive: bool = True) -> float:
        if not predicted and not ground_truth: return 1.0
        if not predicted or not ground_truth: return 0.0

        matched_cells = 0.0
        total_gt_cells = sum(len(row.keys()) for row in ground_truth)
        total_pred_cells = sum(len(row.keys()) for row in predicted)

        if row_order_sensitive:
            for i in range(min(len(predicted), len(ground_truth))):
                for key in ground_truth[i].keys():
                    matched_cells += self.score_cell(predicted[i].get(key, ""), ground_truth[i].get(key, ""))
        else:
            for p_idx, gt_idx in self.align_rows(predicted, ground_truth):
                for key in ground_truth[gt_idx].keys():
                    matched_cells += self.score_cell(predicted[p_idx].get(key, ""), ground_truth[gt_idx].get(key, ""))

        if total_pred_cells == 0 or total_gt_cells == 0: return 0.0
        precision = matched_cells / total_pred_cells
        recall = matched_cells / total_gt_cells
        if precision + recall == 0: return 0.0
        return 2 * (precision * recall) / (precision + recall)
