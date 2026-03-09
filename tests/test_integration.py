import os
import json
import pytest
from typer.testing import CliRunner
from docbench.cli import app
from docbench.presets import load_preset

runner = CliRunner()

def test_probe_command_fast_feedback(tmpdir):
    pipeline_file = os.path.join(str(tmpdir), "pipe.py")
    with open(pipeline_file, "w") as f: f.write("def pipeline(path):\n    return {'vendor_name': 'Test'}")
    result = runner.invoke(app, ["probe", "--pipeline", pipeline_file, "--preset", "invoices"])
    assert result.exit_code == 0
    assert "Probe complete" in result.stdout

def test_full_run_preset_invoices_with_mock_pipeline(tmpdir):
    pipeline_file = os.path.join(str(tmpdir), "pipe.py")
    with open(pipeline_file, "w") as f: f.write("def pipeline(path):\n    return {'vendor_name': 'Apple Inc.', 'total_amount': 100.0, 'invoice_date': '2025-01-01', 'line_items': []}")
    result_dir = os.path.join(str(tmpdir), "results")
    os.makedirs(result_dir)
    result = runner.invoke(app, ["run", "--pipeline", pipeline_file, "--preset", "invoices", "--mode", "fast", "--output", result_dir])
    assert result.exit_code == 0
    assert os.path.exists(os.path.join(result_dir, "docbench_results.json"))
    assert os.path.exists(os.path.join(result_dir, "docbench_report.html"))

def test_ci_command(tmpdir):
    pipeline_file = os.path.join(str(tmpdir), "pipe.py")
    with open(pipeline_file, "w") as f: f.write("def pipeline(path):\n    return {'vendor_name': 'Apple Inc.', 'total_amount': 100.0, 'invoice_date': '2025-01-01', 'line_items': []}")
    config_file = os.path.join(str(tmpdir), "docbench.yml")
    with open(config_file, "w") as f: f.write("thresholds:\n  overall: 0.0\nmode: ci")
    schema, corpus = load_preset("invoices")
    schema_file = os.path.join(str(tmpdir), "schema.json")
    with open(schema_file, "w") as f: f.write(schema.model_dump_json())
    result = runner.invoke(app, ["ci", "--pipeline", pipeline_file, "--corpus", corpus.corpus_dir, "--schema", schema_file, "--config", config_file])
    assert result.exit_code == 0
    assert "All CI Checks Passed!" in result.stdout

def test_list_presets():
    result = runner.invoke(app, ["list-presets"])
    assert result.exit_code == 0
    assert "invoices" in result.stdout
    assert "receipts" in result.stdout
