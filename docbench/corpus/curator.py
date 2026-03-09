from pydantic import BaseModel
from typing import Optional, Any
from docbench.schema import Schema
from docbench.corpus import Corpus, CorpusDocument

class ConsistencyResult(BaseModel):
    document_path: str
    uncertainty_score: float
    run_outputs: list[dict]
    most_likely_output: dict

class Curator:
    def __init__(self): pass

    def run_consistency_sampling(self, pipeline: callable, documents: list[str], n_runs: int = 3) -> list[ConsistencyResult]:
        results = []
        for doc in documents:
            outputs = []
            for _ in range(n_runs):
                try: outputs.append(pipeline(doc))
                except Exception: outputs.append({})

            most_likely = {}
            if not outputs:
                most_likely = {}
                uncertainty = 1.0
            else:
                all_keys = set()
                for out in outputs: all_keys.update(out.keys())

                uncertainty = 0.0
                for k in all_keys:
                    vals = [str(out.get(k)) for out in outputs if k in out]
                    if len(set(vals)) == 1: most_likely[k] = outputs[0][k]
                    else:
                        most_likely[k] = outputs[0].get(k)
                        uncertainty += 0.5
                uncertainty = min(1.0, uncertainty / max(1, len(all_keys)))

            results.append(ConsistencyResult(document_path=doc, uncertainty_score=uncertainty, run_outputs=outputs, most_likely_output=most_likely))
        return results

    def prioritize_for_labeling(self, results: list[ConsistencyResult]) -> list[ConsistencyResult]:
        return sorted(results, key=lambda r: r.uncertainty_score, reverse=True)

    def interactive_label_session(self, results: list[ConsistencyResult], schema: Schema, output_corpus: str) -> None:
        from rich.console import Console
        console = Console()
        console.print("[bold green]Starting Interactive Labeling Session[/bold green]")

        corpus = Corpus(output_corpus)
        for i, res in enumerate(results):
            console.print(f"\n[cyan]Document {i+1}/{len(results)}: {res.document_path}[/cyan]")
            console.print(f"Uncertainty Score: {res.uncertainty_score:.2f}")
            console.print("Predicted Output:")
            console.print(res.most_likely_output)
            doc = CorpusDocument(id=f"doc_{len(corpus.documents)+1}", image_path=res.document_path, ground_truth=res.most_likely_output, labeler_confidence=1.0 - res.uncertainty_score)
            corpus.add_document(doc)

        console.print(f"[bold green]Saved {len(results)} documents to {output_corpus}[/bold green]")
