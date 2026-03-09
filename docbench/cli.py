import typer
import os
import json
import importlib.util
from typing import Optional
from rich.console import Console

from docbench.schema import Schema
from docbench.corpus import Corpus
from docbench.runner import BenchmarkRunner, BenchmarkConfig, RunMode
from docbench.report import ReportGenerator, run_server
from docbench.presets import load_preset, PRESET_REGISTRY

app = typer.Typer(help="Docbench - Quality OS for Document AI")
console = Console()

def load_pipeline(pipeline_path: str):
    if not os.path.exists(pipeline_path):
        console.print(f"[red]Error: Pipeline file '{pipeline_path}' not found.[/red]")
        raise typer.Exit(1)

    spec = importlib.util.spec_from_file_location("pipeline_module", pipeline_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "pipeline"):
        console.print(f"[red]Error: Could not find 'pipeline' function in {pipeline_path}[/red]")
        raise typer.Exit(1)

    return module.pipeline

def load_schema(schema_path: str) -> Schema:
    if not os.path.exists(schema_path):
        console.print(f"[red]Error: Schema file '{schema_path}' not found.[/red]")
        raise typer.Exit(1)

    with open(schema_path, "r") as f:
        data = json.load(f)
    return Schema(**data)

@app.command()
def run(
    pipeline: str = typer.Option(..., help="Path to Python file containing pipeline function"),
    corpus: Optional[str] = typer.Option(None, help="Path to corpus directory"),
    schema: Optional[str] = typer.Option(None, help="Path to schema JSON"),
    preset: Optional[str] = typer.Option(None, help="Use a built-in preset (invoices, receipts, forms)"),
    mode: str = typer.Option("full", help="Run mode: fast, full, ci"),
    output: str = typer.Option("./results", help="Directory to save reports")
):
    """Run benchmark for a pipeline."""
    pipe_func = load_pipeline(pipeline)

    if preset:
        schema_obj, corpus_obj = load_preset(preset)
        console.print(f"[green]Using preset: {preset}[/green]")
    else:
        if not corpus or not schema:
            console.print("[red]Error: Must provide either --preset OR both --corpus and --schema[/red]")
            raise typer.Exit(1)
        schema_obj = load_schema(schema)
        corpus_obj = Corpus(corpus)

    run_mode = RunMode(mode.lower())

    console.print(f"[bold]docbench v0.1.0[/bold]")
    console.print(f"Corpus: {len(corpus_obj.documents)} documents")
    console.print(f"Mode: {run_mode.value} | Workers: 4 | Runs per document: 3")

    config = BenchmarkConfig(
        pipeline=pipe_func,
        corpus=corpus_obj,
        schema=schema_obj,
        mode=run_mode,
        n_runs=3,
        max_workers=4
    )

    runner = BenchmarkRunner()
    result = runner.run(config)

    console.print("\n[bold]RESULTS[/bold]")
    console.print("─────────────────────────────────────────")
    console.print(f"Overall accuracy:     {result.overall_accuracy.mean*100:.1f}% ± {result.overall_accuracy.std*100:.1f}%")
    console.print(f"Instability rate:     {result.instability_rate*100:.1f}%")

    if result.ground_truth_audit.potential_errors:
        console.print(f"\n[yellow]⚠ Ground truth audit: {len(result.ground_truth_audit.potential_errors)} potential labeling errors detected[/yellow]")

    if result.corpus_coverage.warning:
        console.print(f"[yellow]⚠ Corpus coverage: {result.corpus_coverage.warning}[/yellow]")

    report_gen = ReportGenerator(output)
    json_path, html_path = report_gen.generate(result)

    console.print(f"\nReport: {html_path}")
    console.print(f"JSON:   {json_path}")
    console.print("─────────────────────────────────────────")

@app.command()
def list_presets():
    """List available built-in presets."""
    console.print("[bold]Available Presets:[/bold]")
    for name, config in PRESET_REGISTRY.items():
        console.print(f"- [cyan]{name}[/cyan]: {config.description}")

@app.command()
def serve(results: str = typer.Option("./results", help="Directory containing report JSON/HTML")):
    """Start local dashboard server."""
    run_server(results_dir=results, port=8080)

@app.command()
def probe(
    pipeline: str = typer.Option(..., help="Path to Python file containing pipeline function"),
    preset: str = typer.Option("invoices", help="Preset to use for probing")
):
    """Run pipeline on a few documents to verify contract."""
    pipe_func = load_pipeline(pipeline)
    schema_obj, corpus_obj = load_preset(preset)

    docs_to_test = corpus_obj.documents[:3]
    console.print(f"Probing {len(docs_to_test)} documents...")

    for doc in docs_to_test:
        try:
            res = pipe_func(doc.image_path)
            if not isinstance(res, dict):
                console.print(f"[red]Error: Pipeline returned {type(res)}, expected dict[/red]")
                raise typer.Exit(1)
            console.print(f"[green]✓ Document {doc.id} processed successfully[/green]")
        except Exception as e:
            console.print(f"[red]✗ Document {doc.id} failed: {e}[/red]")
            raise typer.Exit(1)

    console.print("[bold green]Probe complete. Pipeline contract valid![/bold green]")

@app.command()
def ci(
    pipeline: str = typer.Option(..., help="Path to Python file containing pipeline function"),
    corpus: Optional[str] = typer.Option(None, help="Path to corpus directory"),
    schema: Optional[str] = typer.Option(None, help="Path to schema JSON"),
    config: str = typer.Option("docbench.yml", help="Path to CI config YAML")
):
    """Run in CI mode with thresholds."""
    import yaml
    if not os.path.exists(config):
        console.print(f"[red]Error: Config file {config} not found[/red]")
        raise typer.Exit(1)

    with open(config, "r") as f:
        ci_config = yaml.safe_load(f)

    pipe_func = load_pipeline(pipeline)
    schema_obj = load_schema(schema)
    corpus_obj = Corpus(corpus)

    run_config = BenchmarkConfig(
        pipeline=pipe_func,
        corpus=corpus_obj,
        schema=schema_obj,
        mode=RunMode.CI,
        n_runs=3
    )

    runner = BenchmarkRunner()
    result = runner.run(run_config)

    thresholds = ci_config.get("thresholds", {})
    failed = False

    overall_thresh = thresholds.get("overall", 0.90)
    if result.overall_accuracy.mean < overall_thresh:
        console.print(f"[red]✗ Overall accuracy {result.overall_accuracy.mean*100:.1f}% below threshold {overall_thresh*100:.1f}%[/red]")
        failed = True

    field_thresholds = thresholds.get("fields", {})
    for f, thresh in field_thresholds.items():
        val = result.accuracy_by_field.get(f)
        if val and val.mean < thresh:
            console.print(f"[red]✗ Field '{f}' accuracy {val.mean*100:.1f}% below threshold {thresh*100:.1f}%[/red]")
            failed = True

    inst_thresh = ci_config.get("instability_threshold", 0.20)
    if result.instability_rate > inst_thresh and ci_config.get("fail_on_instability", True):
        console.print(f"[red]✗ Instability rate {result.instability_rate*100:.1f}% above threshold {inst_thresh*100:.1f}%[/red]")
        failed = True

    if failed:
        console.print("\n[bold red]CI Checks Failed[/bold red]")
        raise typer.Exit(1)

    console.print("[bold green]All CI Checks Passed![/bold green]")

if __name__ == "__main__":
    app()