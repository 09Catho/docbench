from enum import Enum
from typing import List
import random
from docbench.corpus import Corpus, CorpusDocument

class RunMode(Enum):
    FAST = "fast"
    FULL = "full"
    CI = "ci"

def select_fast_mode_documents(corpus: Corpus) -> List[CorpusDocument]:
    tiers_needed = {"easy": 15, "medium": 20, "hard": 10, "pathological": 5}
    selected = []

    docs_by_tier = {
        "easy": corpus.get_by_tier("easy"),
        "medium": corpus.get_by_tier("medium"),
        "hard": corpus.get_by_tier("hard"),
        "pathological": corpus.get_by_tier("pathological")
    }

    for tier, needed in tiers_needed.items():
        available = docs_by_tier[tier]
        if len(available) <= needed:
            selected.extend(available)
        else:
            clusters = {}
            for doc in available:
                cluster = doc.layout_cluster if doc.layout_cluster is not None else 0
                if cluster not in clusters: clusters[cluster] = []
                clusters[cluster].append(doc)

            tier_selected = []
            cluster_keys = list(clusters.keys())
            while len(tier_selected) < needed and cluster_keys:
                for k in cluster_keys:
                    if clusters[k] and len(tier_selected) < needed: tier_selected.append(clusters[k].pop(0))
                cluster_keys = [k for k in cluster_keys if clusters[k]]

            selected.extend(tier_selected)

    return selected
