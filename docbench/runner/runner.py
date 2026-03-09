import os
import time
import inspect
import json
from uuid import uuid4
from datetime import datetime, timezone
from pydantic import BaseModel
from typing import Callable, Optional, List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from rich.progress import Progress

from docbench.schema import Schema
from docbench.corpus import Corpus, CorpusDocument, CoverageAnalyzer, CoverageReport, HashCache, CacheStats
from docbench.scoring import CompositeScorer, DocumentScore, ConfidenceResult, compute_confidence
from docbench.taxonomy import FailureTaxonomyClassifier, FailureCategory
from docbench.ground_truth import GroundTruthAuditor, AuditReport
from .modes import RunMode, select_fast_mode_documents
from .executor import PipelineExecutor, ExecutionResult
import xxhash

class BenchmarkConfig(BaseModel):
    pipeline: Callable
    corpus: Corpus
    schema: Schema
    mode: RunMode = RunMode.FULL
    n_runs: int = 3
    max_workers: int = 4
    timeout_seconds: int = 60
    cache_enabled: bool = True
    model_config = {"arbitrary_types_allowed": True}

class BenchmarkResult(BaseModel):
    run_id: str
    timestamp: str
    config_hash: str
    document_scores: list[DocumentScore]
    failure_taxonomy: dict[str, dict[str, int]]
    ground_truth_audit: AuditReport
    overall_accuracy: ConfidenceResult
    accuracy_by_tier: dict[str, ConfidenceResult]
    accuracy_by_field: dict[str, ConfidenceResult]
    instability_rate: float
    stable_accuracy: float
    unstable_accuracy: float
    corpus_coverage: CoverageReport
    total_pipeline_calls: int
    total_duration_seconds: float
    avg_duration_per_document: float

class BenchmarkRunner:
    def __init__(self):
        self.executor = PipelineExecutor()
        self.scorer = CompositeScorer()
        self.taxonomy_classifier = FailureTaxonomyClassifier()
        self.auditor = GroundTruthAuditor()
        self.coverage_analyzer = CoverageAnalyzer()
        self.cache = HashCache()

    def run(self, config: BenchmarkConfig) -> BenchmarkResult:
        run_id = str(uuid4())
        start_time = time.time()

        if config.mode == RunMode.FAST: documents = select_fast_mode_documents(config.corpus)
        else: documents = config.corpus.documents

        try: pipeline_source = inspect.getsource(config.pipeline)
        except Exception: pipeline_source = "unknown"

        schema_json = config.schema.model_dump_json()
        config_hash = xxhash.xxh64(pipeline_source + schema_json).hexdigest()

        document_scores = []
        total_pipeline_calls = 0

        cache_enabled = config.cache_enabled and config.mode == RunMode.CI
        docs_to_run = []
        cached_scores = []

        for doc in documents:
            if cache_enabled:
                doc_content = b""
                if os.path.exists(doc.image_path):
                    with open(doc.image_path, "rb") as f: doc_content = f.read()
                cache_key = self.cache._generate_key(pipeline_source, schema_json, doc_content)
                cached_score = self.cache.get(cache_key)
                if cached_score:
                    cached_scores.append(cached_score)
                    continue
            docs_to_run.append(doc)

        print(f"Cache hit: {len(cached_scores)}/{len(documents)} documents. Running {len(docs_to_run)} new documents.")

        with Progress() as progress:
            task = progress.add_task("[cyan]Running Benchmark...", total=len(docs_to_run))
            with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
                futures = {executor.submit(self._run_document, doc, config, pipeline_source, schema_json): doc for doc in docs_to_run}
                for future in as_completed(futures):
                    doc_score, calls = future.result()
                    document_scores.append(doc_score)
                    total_pipeline_calls += calls
                    progress.update(task, advance=1)

        document_scores.extend(cached_scores)
        duration = time.time() - start_time

        overall_scores = []
        tier_scores = {"easy": [], "medium": [], "hard": [], "pathological": []}
        field_scores = {f: [] for f in config.schema.fields}
        stable_docs = []
        unstable_docs = []
        failure_counts = {f: {} for f in config.schema.fields}

        for doc_score in document_scores:
            overall_scores.append(doc_score.overall_score)
            doc = next((d for d in documents if d.id == doc_score.document_id), None)
            tier = doc.difficulty_tier if doc else "medium"
            if tier in tier_scores: tier_scores[tier].append(doc_score.overall_score)

            if doc_score.is_stable: stable_docs.append(doc_score.overall_score)
            else: unstable_docs.append(doc_score.overall_score)

            for f_score in doc_score.field_scores:
                field_scores[f_score.field_name].append(f_score.score)
                cat = self.taxonomy_classifier.classify(f_score, doc.image_path if doc else "", None)
                if f_score.score < 1.0:
                    cat_name = cat.value
                    if cat_name not in failure_counts[f_score.field_name]: failure_counts[f_score.field_name][cat_name] = 0
                    failure_counts[f_score.field_name][cat_name] += 1

        return BenchmarkResult(
            run_id=run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            config_hash=config_hash,
            document_scores=document_scores,
            failure_taxonomy=failure_counts,
            ground_truth_audit=self.auditor.audit(config.corpus, document_scores),
            overall_accuracy=compute_confidence(overall_scores),
            accuracy_by_tier={t: compute_confidence(scores) for t, scores in tier_scores.items() if scores},
            accuracy_by_field={f: compute_confidence(scores) for f, scores in field_scores.items() if scores},
            instability_rate=len(unstable_docs) / max(1, len(document_scores)),
            stable_accuracy=sum(stable_docs) / max(1, len(stable_docs)),
            unstable_accuracy=sum(unstable_docs) / max(1, len(unstable_docs)),
            corpus_coverage=self.coverage_analyzer.analyze(config.corpus),
            total_pipeline_calls=total_pipeline_calls,
            total_duration_seconds=duration,
            avg_duration_per_document=duration / max(1, len(documents))
        )

    def _run_document(self, doc: CorpusDocument, config: BenchmarkConfig, pipeline_source: str, schema_json: str):
        scores = []
        outputs = []
        for _ in range(config.n_runs):
            exec_res = self.executor.execute(config.pipeline, doc.image_path, config.schema, config.timeout_seconds)
            predicted = exec_res.output if exec_res.output is not None else {}
            outputs.append(predicted)
            doc_score = self.scorer.score_document(doc.id, config.schema, predicted, doc.ground_truth)
            scores.append(doc_score.overall_score)

        conf = compute_confidence(scores)
        final_doc_score = self.scorer.score_document(doc.id, config.schema, outputs[-1], doc.ground_truth)
        final_doc_score.is_stable = conf.is_stable
        final_doc_score.run_scores = scores
        final_doc_score.overall_score = conf.mean

        doc_content = b""
        if os.path.exists(doc.image_path):
            with open(doc.image_path, "rb") as f: doc_content = f.read()
        cache_key = self.cache._generate_key(pipeline_source, schema_json, doc_content)
        self.cache.set(cache_key, final_doc_score)

        return final_doc_score, config.n_runs
