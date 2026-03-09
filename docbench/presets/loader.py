import os
import json
import random
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from docbench.schema import Schema, Field, FieldType, Comparison
from docbench.corpus import Corpus, CorpusDocument

class PresetConfig(BaseModel):
    schema: Schema
    corpus_dir: str
    description: str

invoice_schema = Schema(
    name="invoice",
    fields={
        "vendor_name": Field(type=FieldType.STRING, comparison=Comparison.SEMANTIC, tolerance=0.85),
        "total_amount": Field(type=FieldType.CURRENCY, comparison=Comparison.NUMERIC, tolerance=0.01),
        "invoice_date": Field(type=FieldType.DATE, comparison=Comparison.EXACT),
        "line_items": Field(type=FieldType.TABLE, comparison=Comparison.CELL_F1, row_order_sensitive=False),
    }
)

receipt_schema = Schema(name="receipt", fields={"merchant": Field(type=FieldType.STRING, comparison=Comparison.SEMANTIC), "total": Field(type=FieldType.CURRENCY, comparison=Comparison.NUMERIC), "date": Field(type=FieldType.DATE, comparison=Comparison.EXACT)})
form_schema = Schema(name="form", fields={"first_name": Field(type=FieldType.STRING, comparison=Comparison.EXACT), "last_name": Field(type=FieldType.STRING, comparison=Comparison.EXACT), "signature_date": Field(type=FieldType.DATE, comparison=Comparison.EXACT)})

PRESET_REGISTRY = {
    "invoices": PresetConfig(schema=invoice_schema, corpus_dir="data/presets/invoices", description="50 public domain B2B invoices"),
    "receipts": PresetConfig(schema=receipt_schema, corpus_dir="data/presets/receipts", description="50 retail receipts from CORD dataset"),
    "forms": PresetConfig(schema=form_schema, corpus_dir="data/presets/forms", description="50 structured forms from FUNSD dataset"),
}

def generate_synthetic_invoices(output_dir: str, num_invoices: int = 50):
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    corpus_jsonl_path = os.path.join(output_dir, "corpus.jsonl")
    vendors = ["Apple Inc.", "Microsoft Corp.", "Google LLC", "Amazon.com", "Netflix", "Tesla Motors"]
    items = ["MacBook Pro", "Server Hosting", "Cloud Storage", "Office Supplies", "Consulting Services", "License Fee"]
    documents = []

    for i in range(1, num_invoices + 1):
        vendor = random.choice(vendors)
        date = f"2025-01-{random.randint(1, 31):02d}"
        num_items = random.randint(1, 4)
        line_items = []
        total = 0.0

        for _ in range(num_items):
            desc = random.choice(items)
            qty = random.randint(1, 5)
            price = random.randint(10, 1000) + random.choice([0.0, 0.50, 0.99])
            line_total = qty * price
            total += line_total
            line_items.append({"description": desc, "qty": str(qty), "price": f"{price:.2f}"})

        gt = {"vendor_name": vendor, "total_amount": round(total, 2), "invoice_date": date, "line_items": line_items}
        img_filename = f"inv_{i:03d}.jpg"
        img_path = os.path.join(images_dir, img_filename)

        img = Image.new("RGB", (800, 1000), color=(255, 255, 255))
        d = ImageDraw.Draw(img)
        try: font = ImageFont.load_default()
        except: font = None

        d.text((50, 50), f"INVOICE", fill=(0,0,0), font=font)
        d.text((50, 100), f"Vendor: {vendor}", fill=(0,0,0), font=font)
        d.text((50, 130), f"Date: {date}", fill=(0,0,0), font=font)

        y = 200
        for item in line_items:
            d.text((50, y), f"{item['qty']} x {item['description']} @ ${item['price']}", fill=(0,0,0), font=font)
            y += 30

        d.text((50, y + 50), f"Total: ${total:.2f}", fill=(0,0,0), font=font)
        img.save(img_path)

        tier = "easy" if num_items <= 2 else "medium"
        documents.append(CorpusDocument(id=f"inv_{i:03d}", image_path=f"images/{img_filename}", ground_truth=gt, difficulty_tier=tier))

    with open(corpus_jsonl_path, "w") as f:
        for doc in documents: f.write(json.dumps(doc.model_dump()) + "\n")

def load_preset(name: str) -> tuple[Schema, Corpus]:
    if name not in PRESET_REGISTRY: raise ValueError(f"Preset '{name}' not found. Available presets: {list(PRESET_REGISTRY.keys())}")
    config = PRESET_REGISTRY[name]
    if name == "invoices" and not os.path.exists(os.path.join(config.corpus_dir, "corpus.jsonl")): generate_synthetic_invoices(config.corpus_dir)
    return config.schema, Corpus(config.corpus_dir)
