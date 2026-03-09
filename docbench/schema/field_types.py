from enum import Enum

class FieldType(Enum):
    STRING = "string"
    CURRENCY = "currency"
    NUMBER = "number"
    DATE = "date"
    TABLE = "table"
    ENUM = "enum"
    ADDRESS = "address"
    BOOLEAN = "boolean"

class Comparison(Enum):
    SEMANTIC = "semantic"
    EXACT = "exact"
    NUMERIC = "numeric"
    CELL_F1 = "cell_f1"
    COMPONENT = "component"
