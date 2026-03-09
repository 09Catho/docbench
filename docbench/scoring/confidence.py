from pydantic import BaseModel
import scipy.stats as st
import numpy as np

class ConfidenceResult(BaseModel):
    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    is_stable: bool
    run_scores: list[float]

def compute_confidence(scores: list[float]) -> ConfidenceResult:
    mean = np.mean(scores)
    std = np.std(scores, ddof=1) if len(scores) > 1 else 0.0
    n = len(scores)
    if n > 1 and std > 0:
        ci_lower, ci_upper = st.t.interval(0.95, n-1, loc=mean, scale=std/np.sqrt(n))
    else:
        ci_lower = mean
        ci_upper = mean

    is_stable = True
    for i in range(len(scores)):
        for j in range(i+1, len(scores)):
            if abs(scores[i] - scores[j]) > 0.1:
                is_stable = False
                break

    return ConfidenceResult(
        mean=mean, std=std, ci_lower=ci_lower, ci_upper=ci_upper,
        is_stable=is_stable, run_scores=scores
    )
