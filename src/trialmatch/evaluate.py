"""Offline evaluation.

Two rows, reported separately because they measure different things:

teaching  The original 12 hand-written trials x 12 synthetic patients (`data/patients.json`). A wiring check.
  - top1_precision: top recommendation is a gold-relevant trial (patients with >=1 relevant trial)
  - recall@3: gold-relevant trials surfaced as eligible/likely_eligible in the top 3
  - safety: share of gold-ineligible (patient, trial) pairs that were NOT recommended as eligible/likely_eligible
  - retrieval_recall@8: gold-relevant trials present in the hybrid retriever's candidate set

ctgov     30 synthetic patient notes (`data/eval/ctgov_patients.json`) against the real ClinicalTrials.gov snapshot,
          with author-assigned labels in `data/eval/ctgov_qrels.jsonl` (protocol: README, "Labelling protocol").
  - retrieval (per retriever: bm25, dense, hybrid): nDCG@10 with graded gains (0/1/2), recall@10 (grade >= 1 among
    judged trials), P@5 (grade >= 1). Unjudged trials count as non-relevant; the judged pool is the union of the top-15
    of all three retrievers plus every trial the matcher recommended, so all top-10s are fully judged.
  - eligibility (end-to-end matcher, k=10): precision of eligible/likely_eligible against gold "eligible"; the share of
    recommendations that are gold-ineligible; the share of gold-ineligible pairs that were recommended.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

from .matcher import DATA, TrialMatcher, build_query
from .parsing import parse_note

POSITIVE = {"eligible", "likely_eligible"}
EVAL_DIR = DATA / "eval"
METHODS = ("bm25", "dense", "hybrid")


# ---------------------------------------------------------------------------------------------------
# Teaching set (unchanged metric definitions)
# ---------------------------------------------------------------------------------------------------
def evaluate(matcher: TrialMatcher | None = None) -> dict:
    matcher = matcher or TrialMatcher(corpus="teaching")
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
        "corpus": "teaching",
        "patients": len(patients),
        "trials": len(matcher.trials),
        "mode": matcher.llm.mode,
        "dense_backend": matcher.retriever.encoder.backend,
        "top1_precision": round(top1 / top1_n, 3),
        "recall@3": round(rec_hit / rec_n, 3),
        "safety": round(safe / safe_n, 3),
        "retrieval_recall@8": round(ret_hit / rec_n, 3),
        "ms_per_patient": round(1000 * elapsed / len(patients), 1),
    }


# ---------------------------------------------------------------------------------------------------
# Real corpus
# ---------------------------------------------------------------------------------------------------
def load_eval_patients(path: str | Path | None = None) -> list[dict]:
    return json.loads(Path(path or EVAL_DIR / "ctgov_patients.json").read_text())


def load_qrels(path: str | Path | None = None) -> dict[str, dict[str, dict]]:
    """{patient_id: {nct_id: {"rel": 0|1|2, "elig": "eligible"|"ineligible"|"unknown"|None, "why": str}}}"""
    out: dict[str, dict[str, dict]] = {}
    for line in Path(path or EVAL_DIR / "ctgov_qrels.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out.setdefault(row["patient"], {})[row["nct"]] = row
    return out


def ndcg_at_k(ranked: list[str], gains: dict[str, int], k: int = 10) -> float:
    dcg = sum(gains.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def rankings(matcher: TrialMatcher, note: str, depth: int) -> dict[str, list[str]]:
    query = build_query(note, parse_note(note))
    return {m: [h.trial.id for h in matcher.retriever.search(query, k=depth, method=m)] for m in METHODS}


def write_pools(depth: int = 15, out: str | Path | None = None, matcher: TrialMatcher | None = None) -> Path:
    """Pool = top-`depth` of BM25 U dense U hybrid U matcher recommendations, one JSON line per (patient, trial)."""
    matcher = matcher or TrialMatcher(corpus="ctgov")
    out = Path(out or EVAL_DIR / "ctgov_pool.jsonl")
    rows = []
    for p in load_eval_patients():
        ranks = rankings(matcher, p["note"], depth)
        _, matches = matcher.match(p["note"], k=10)
        system = [m.trial_id for m in matches if m.status in POSITIVE]
        ids = dict.fromkeys([t for m in METHODS for t in ranks[m]] + system)
        for nct in ids:
            rows.append({"patient": p["id"], "nct": nct,
                         "sources": [m for m in METHODS if nct in ranks[m]] + (["system"] if nct in system else [])})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return out


def evaluate_ctgov(matcher: TrialMatcher | None = None, qrels: dict | None = None, k: int = 10,
                   patients_path: str | Path | None = None) -> dict:
    matcher = matcher or TrialMatcher(corpus="ctgov")
    qrels = qrels if qrels is not None else load_qrels()
    patients = [p for p in load_eval_patients(patients_path) if p["id"] in qrels]
    retrieval = {m: {"ndcg@10": [], "recall@10": [], "recall@10_grade2": [], "p@5": []} for m in METHODS}
    ceiling: list[float] = []
    by_status: dict[str, Counter] = {"eligible": Counter(), "likely_eligible": Counter()}
    statuses: Counter = Counter()
    rec_labels: Counter = Counter()
    gold_inel = gold_inel_rec = gold_elig = gold_elig_rec = 0
    unjudged_recs = 0
    scored: list[tuple[float, str]] = []  # (score, gold label) of every recommendation, for the risk-coverage table
    start = time.perf_counter()
    for p in patients:
        judged = qrels[p["id"]]
        gains = {n: r["rel"] for n, r in judged.items() if r["rel"] > 0}
        high = {n for n, g in gains.items() if g == 2}
        if gains:
            ceiling.append(min(10, len(gains)) / len(gains))
        ranks = rankings(matcher, p["note"], k)
        for m in METHODS:
            top = ranks[m]
            retrieval[m]["ndcg@10"].append(ndcg_at_k(top, gains, 10))
            if gains:
                retrieval[m]["recall@10"].append(len(set(top[:10]) & set(gains)) / len(gains))
            if high:
                retrieval[m]["recall@10_grade2"].append(len(set(top[:10]) & high) / len(high))
            retrieval[m]["p@5"].append(sum(t in gains for t in top[:5]) / 5)
        _, matches = matcher.match(p["note"], k=k)
        recommended = {x.trial_id for x in matches if x.status in POSITIVE}
        statuses.update(x.status for x in matches)
        for x in matches:
            if x.status not in POSITIVE:
                continue
            label = (judged.get(x.trial_id) or {}).get("elig")
            if label is None:
                unjudged_recs += 1
                label = "unjudged"
            rec_labels[label] += 1
            scored.append((x.score, label))
            by_status[x.status][label] += 1
        for nct, row in judged.items():
            if row.get("elig") == "ineligible":
                gold_inel += 1
                gold_inel_rec += nct in recommended
            elif row.get("elig") == "eligible":
                gold_elig += 1
                gold_elig_rec += nct in recommended
    elapsed = time.perf_counter() - start
    n_rec = sum(rec_labels.values())

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 3) if xs else 0.0

    labels = [r for j in qrels.values() for r in j.values()]
    return {
        "corpus": "ctgov",
        "patients": len(patients),
        "trials": len(matcher.trials),
        "judged_pairs": len(labels),
        "relevance_counts": dict(Counter(r["rel"] for r in labels)),
        "eligibility_counts": dict(Counter(r["elig"] for r in labels if r.get("elig"))),
        "mode": matcher.llm.mode,
        "dense_backend": matcher.retriever.encoder.backend,
        "retrieval": {m: {name: mean(v) for name, v in d.items()} for m, d in retrieval.items()},
        "recall@10_ceiling": mean(ceiling),
        "eligibility": {
            "recommended": n_rec,
            "recommended_by_label": dict(rec_labels),
            "precision_eligible": round(rec_labels["eligible"] / n_rec, 3) if n_rec else None,
            "precision_eligible_or_unknown": round((rec_labels["eligible"] + rec_labels["unknown"]) / n_rec, 3) if n_rec else None,
            "unsafe_rate": round(rec_labels["ineligible"] / n_rec, 3) if n_rec else None,
            "gold_ineligible_recommended_rate": round(gold_inel_rec / gold_inel, 3) if gold_inel else None,
            "gold_eligible_recall": round(gold_elig_rec / gold_elig, 3) if gold_elig else None,
            "by_status": {st: {"n": sum(c.values()), "precision_eligible": round(c["eligible"] / sum(c.values()), 3) if c else None,
                               "unsafe_rate": round(c["ineligible"] / sum(c.values()), 3) if c else None} for st, c in by_status.items()},
            "status_counts": dict(statuses),
            "unjudged_recommendations": unjudged_recs,
            "risk_coverage": risk_coverage(scored),
        },
        "ms_per_patient": round(1000 * elapsed / max(len(patients), 1), 1),
    }


def risk_coverage(scored: list[tuple[float, str]], thresholds=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9)) -> list[dict]:
    """Selective-prediction view: keep only recommendations with score >= t and report what is left.

    A diagnostic, not a tuned operating point: the matcher's default is unchanged (every eligible/likely_eligible)."""
    rows = []
    for t in thresholds:
        kept = [label for s, label in scored if s >= t]
        n = len(kept)
        rows.append({"min_score": t, "recommended": n,
                     "unsafe_rate": round(kept.count("ineligible") / n, 3) if n else None,
                     "precision_eligible": round(kept.count("eligible") / n, 3) if n else None})
    return rows


def evaluate_heldout(matcher: TrialMatcher | None = None) -> dict:
    """20 held-out notes written and labelled after the safety fix was frozen (README, "Held-out test").

    Labels cover each patient's hybrid top-10; recommendations outside it are counted as `unjudged`."""
    r = evaluate_ctgov(matcher, load_qrels(EVAL_DIR / "heldout_qrels_full.jsonl"), patients_path=EVAL_DIR / "heldout_patients.json")
    return {**r, "corpus": "ctgov-heldout"}


def main(corpus: str = "all", out: str | None = None) -> None:
    result: dict = {}
    if corpus in ("all", "teaching"):
        result["teaching"] = evaluate()
    if corpus in ("all", "ctgov"):
        result["ctgov"] = evaluate_ctgov()
    if corpus in ("all", "heldout"):
        result["heldout"] = evaluate_heldout()
    text = json.dumps(result, indent=2)
    print(text)
    if out:
        Path(out).write_text(text + "\n")


if __name__ == "__main__":
    main()
