from docbench import Schema, Field, FieldType, Comparison

def test_schema_initialization():
    invoice_schema = Schema(
        name="invoice",
        fields={
            "vendor_name": Field(type=FieldType.STRING, comparison=Comparison.SEMANTIC, tolerance=0.85),
            "total_amount": Field(type=FieldType.CURRENCY, comparison=Comparison.NUMERIC, tolerance=0.01),
            "invoice_date": Field(type=FieldType.DATE, comparison=Comparison.EXACT),
            "line_items": Field(type=FieldType.TABLE, comparison=Comparison.CELL_F1, row_order_sensitive=False),
        }
    )

    assert len(invoice_schema.fields) == 4
    output = {"vendor_name": "Apple Inc.", "invoice_date": "2025-01-03"}
    missing = invoice_schema.validate_output(output)
    assert "total_amount" in missing
    assert "line_items" in missing
    assert "vendor_name" not in missing
