from enum import Enum

class FailureCategory(Enum):
    HALLUCINATION = "hallucination"
    LAYOUT_CONFUSION = "layout_confusion"
    OCR_DEGRADATION = "ocr_degradation"
    TRUNCATION = "truncation"
    SCHEMA_DRIFT = "schema_drift"
