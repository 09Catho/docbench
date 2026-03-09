import re
from typing import Any, Union, Optional
from dateutil.parser import parse, ParserError
from datetime import date

class DateScorer:
    def normalize(self, value: Union[str, date]) -> Optional[date]:
        if value is None: return None
        if isinstance(value, date): return value
        value = str(value).strip()
        try: return parse(value, fuzzy=True, dayfirst=False).date()
        except ParserError:
            try: return parse(value, fuzzy=True, dayfirst=True).date()
            except ParserError: return None

    def score(self, predicted: Any, ground_truth: Any) -> float:
        if predicted is None and ground_truth is None: return 1.0
        if predicted is None or ground_truth is None: return 0.0

        p = self.normalize(predicted)
        gt = self.normalize(ground_truth)

        if gt is None: return 1.0 if p is None else 0.0
        if p == gt: return 1.0

        if isinstance(predicted, str):
            try:
                if parse(str(predicted), fuzzy=True, dayfirst=True).date() == gt:
                    return 1.0
            except ParserError: pass

        return 0.0
