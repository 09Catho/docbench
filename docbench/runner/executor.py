from pydantic import BaseModel
from typing import Optional, Callable
from docbench.schema import Schema
import time
import multiprocessing

class ExecutionResult(BaseModel):
    output: Optional[dict]
    duration_seconds: float
    error: Optional[str]
    timed_out: bool

def _run_pipeline_worker(pipeline, document_path, queue):
    try: queue.put(pipeline(document_path))
    except Exception as e: queue.put(e)

class PipelineExecutor:
    def execute(self, pipeline: Callable, document_path: str, schema: Schema, timeout: int = 60) -> ExecutionResult:
        start_time = time.time()

        queue = multiprocessing.Queue()
        p = multiprocessing.Process(target=_run_pipeline_worker, args=(pipeline, document_path, queue))
        p.start()

        try:
            result = queue.get(timeout=timeout)
            p.join()

            duration = time.time() - start_time
            if isinstance(result, Exception): return ExecutionResult(output=None, duration_seconds=duration, error=str(result), timed_out=False)
            return ExecutionResult(output=result, duration_seconds=duration, error=None, timed_out=False)

        except multiprocessing.queues.Empty:
            p.terminate()
            p.join()
            return ExecutionResult(output=None, duration_seconds=time.time() - start_time, error="Timeout", timed_out=True)
