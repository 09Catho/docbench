from pydantic import BaseModel
from typing import Optional, List, Any
from .field_types import FieldType, Comparison

class Field(BaseModel):
    type: FieldType
    comparison: Comparison
    required: bool = True
    tolerance: float = 0.0
    row_order_sensitive: bool = True
    synonyms: List[str] = []
    components: List[str] = []
    weight: float = 1.0

class Schema(BaseModel):
    name: str
    version: str = "1.0"
    fields: dict[str, Field]

    def validate_output(self, output: dict) -> list[str]:
        missing = []
        for field_name, field in self.fields.items():
            if field.required and field_name not in output:
                missing.append(field_name)
        return missing
