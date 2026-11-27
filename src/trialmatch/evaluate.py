"""Offline evaluation on the labelled synthetic cohort (data/patients.json).

Metrics
- top1_precision: top recommendation is a gold-relevant trial (patients with >=1 relevant trial)
- recall@3: gold-relevant trials surfaced as eligible/likely_eligible in the top 3
- safety: share of gold-ineligible (patient, trial) pairs that were NOT recommended as eligible/likely_eligible
- retrieval_recall@8: gold-relevant trials present in the hybrid retriever's candidate set
"""
from __future__ import annotations

import json
import time

from .matcher import DATA, TrialMatcher

POSITIVE = {"eligible", "likely_eligible"}


def evaluate(matcher: TrialMatcher | None = None) -> dict:
    matcher = matcher or TrialMatcher()
    patients = json.loads((DATA / "patients.json").read_text())
    top1 = top1_n = rec_hit = rec_n = safe = safe_n = ret_hit = 0
    start = time.perf_counter()
    for p in patients:
        _, matches = matcher.match(p["note"], k=5)
        recommended = [m.trial_id for m in matches if m.status in POSITIVE]
        cands = {h.trial.id for h in matcher.retriever.search(p["note"], k=8)}
        rel, inel = set(p["relevant"]), set(p["ineligible"])
        if rel:
            top1_n += 1
            top1 += bool(recommended) and recommended[0] in rel
            rec_n += len(rel)
            rec_hit += len(rel & set(recommended[:3]))
            ret_hit += len(rel & cands)
        safe_n += len(inel)
        safe += len(inel - set(recommended))
    elapsed = time.perf_counter() - start
    return {
        "patients": len(patients),
        "mode": matcher.llm.mode,
        "dense_backend": matcher.retriever.encoder.backend,
        "top1_precision": round(top1 / top1_n, 3),
        "recall@3": round(rec_hit / rec_n, 3),
        "safety": round(safe / safe_n, 3),
        "retrieval_recall@8": round(ret_hit / rec_n, 3),
        "ms_per_patient": round(1000 * elapsed / len(patients), 1),
    }


def main() -> None:
    print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
