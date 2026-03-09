import re
from typing import Any, Union

class NumericScorer:
    def normalize_currency(self, value: Union[str, float, int]) -> float:
        if value is None: return 0.0
        if isinstance(value, (int, float)): return float(value)
        value = str(value).strip()
        value = re.sub(r'[^\d.,-]', '', value)
        if not value: return 0.0

        dots = value.count('.')
        commas = value.count(',')

        if commas == 1 and dots == 0:
            parts = value.split(',')
            if len(parts[-1]) == 2: value = value.replace(',', '.')
            else: value = value.replace(',', '')
        elif dots == 1 and commas == 0:
            parts = value.split('.')
            if len(parts[-1]) != 2 and len(parts[-1]) == 3 and len(parts) > 1:
                 value = value.replace('.', '')
        elif dots > 0 and commas > 0:
            last_dot = value.rfind('.')
            last_comma = value.rfind(',')
            if last_comma > last_dot: value = value.replace('.', '').replace(',', '.')
            else: value = value.replace(',', '')
        else:
            if commas > 1: value = value.replace(',', '')
            elif dots > 1: value = value.replace('.', '')

        try: return float(value)
        except ValueError: return 0.0

    def score(self, predicted: Any, ground_truth: Any, tolerance: float = 0.01) -> float:
        if predicted is None and ground_truth is None: return 1.0
        if predicted is None or ground_truth is None: return 0.0

        p = self.normalize_currency(predicted)
        gt = self.normalize_currency(ground_truth)

        if gt == 0: return 1.0 if abs(p - gt) <= tolerance else 0.0
        diff = abs(p - gt)
        if diff / gt <= tolerance: return 1.0
        return max(0.0, 1.0 - diff / (gt * 5))
