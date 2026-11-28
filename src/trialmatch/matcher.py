"""End-to-end matcher: parse note -> hybrid retrieve -> hard filters -> criterion-level LLM assessment -> rank."""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from .ctgov import ACTIVE_STATUSES, load_corpus
from .gates import apply_gate, title_gate
from .llm import LLMClient
from .models import CriteriaAssessment, CriterionResult, PatientProfile, Trial, TrialMatch
from .parsing import MUTEX, PRIMARY, _mentions, heuristic_assess, is_administrative, parse_note
from .retrieval import HybridRetriever

DATA = Path(__file__).resolve().parents[2] / "data"
CTGOV_PATH = Path(os.getenv("TRIALMATCH_CTGOV", DATA / "ctgov_trials.jsonl.gz"))
Corpus = Literal["teaching", "ctgov"]

PARSE_SYSTEM = (
    "You are a clinical research coordinator. Extract a structured patient profile from the note. "
    "Lower-case all terms. Put explicitly ruled-out conditions in `negated`. Use lab keys: "
    "hba1c, egfr, bmi, ef, phq9, mmse, moca, eosinophils, uacr, ecog, fev1, fev1_fvc, ntprobnp, psa, ldl, madrs, hamd, das28. "
    "Never infer facts that are not stated."
)
ASSESS_SYSTEM = (
    "You screen patients for clinical trials. For each criterion decide met / not_met / unknown strictly "
    "from the note. For exclusion criteria, 'met' means the patient HAS the excluding condition. "
    "Use 'unknown' when the note is silent on an inclusion criterion. Quote the note in `evidence`."
)
# Diagnoses close enough that a trial for one is a plausible candidate for the other.
RELATED = [{"alzheimer", "mild cognitive impairment", "dementia"}, {"major depressive disorder", "depression"},
           {"non-small cell lung cancer", "small cell lung cancer"}]
ORDER = {"eligible": 0, "likely_eligible": 1, "needs_review": 2, "ineligible": 3}


@lru_cache(maxsize=4)
def load_trials(path: str | None = None) -> tuple[Trial, ...]:
    """The 12 hand-written teaching trials (data/trials.json)."""
    raw = json.loads(Path(path or DATA / "trials.json").read_text())
    return tuple(Trial.model_validate(t) for t in raw)


@lru_cache(maxsize=4)
def load_ctgov(path: str | None = None) -> tuple[Trial, ...]:
    """The ClinicalTrials.gov snapshot produced by `trialmatch ingest`."""
    p = Path(path or CTGOV_PATH)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run `trialmatch ingest` first")
    return tuple(load_corpus(p)[0])


@lru_cache(maxsize=4)
def ctgov_meta(path: str | None = None) -> dict:
    p = Path(path or CTGOV_PATH)
    return load_corpus(p)[1] if p.exists() else {}


def corpus_trials(corpus: Corpus) -> tuple[Trial, ...]:
    return load_trials() if corpus == "teaching" else load_ctgov()


def build_query(note: str, patient: PatientProfile) -> str:
    """Retrieval query: the note minus negated clauses ("no pancreatitis") plus the parsed diagnoses."""
    kept = re.sub(r"\b(?:no|denies|denied|without|negative for|never)\b[^.;,]*", " ", note, flags=re.I)
    return " ".join([kept, *patient.conditions])


def trial_concepts(trial: Trial) -> set[str]:
    text = " ; ".join([trial.condition, *trial.conditions, trial.title])
    return {c for c in PRIMARY if _mentions(c, text)}


def on_topic(trial: Trial, patient: PatientProfile, inclusion: list[CriterionResult]) -> bool:
    mine = set(patient.conditions) & PRIMARY
    for group in RELATED:
        if mine & group:
            mine |= group
    concepts = trial_concepts(trial)
    if concepts:
        return bool(concepts & mine)
    return trial.condition in " ".join(patient.conditions) or bool(inclusion and inclusion[0].verdict == "met")


def hard_filter(trial: Trial, patient: PatientProfile) -> list[str]:
    """Cheap, exact checks that run before any criterion reasoning."""
    reasons = []
    if trial.status not in ACTIVE_STATUSES:
        reasons.append(f"trial status is {trial.status}")
    if patient.age is not None and not (trial.min_age <= patient.age <= trial.max_age):
        reasons.append(f"age {patient.age} outside {trial.min_age}-{trial.max_age}")
    if trial.sex != "all" and patient.sex not in (trial.sex, "unknown"):
        reasons.append(f"trial enrolls {trial.sex} participants only")
    if conflict := phenotype_conflict(trial, patient):
        reasons.append(conflict)
    return reasons


def phenotype_conflict(trial: Trial, patient: PatientProfile) -> str | None:
    """Title/condition-level mismatch on mutually exclusive phenotypes (type 1 vs type 2 diabetes, HER2+ vs HER2-...)."""
    text = " ; ".join([trial.title, *trial.conditions])
    targeted = {c for pair in MUTEX for c in pair if _mentions(c, text)}
    for a, b in MUTEX:
        for mine, theirs in ((a, b), (b, a)):
            if mine in patient.conditions and theirs in targeted and mine not in targeted:
                return f"trial targets {theirs}; note says {mine}"
    return None


def decide(results: list[CriterionResult]) -> tuple[str, float, list[str]]:
    """Safety-first status logic: (status, inclusion coverage, reasons)."""
    inc = [r for r in results if r.kind == "inclusion"]
    clinical = [r for r in inc if not is_administrative(r.criterion)]
    exc_hits = [r for r in results if r.kind == "exclusion" and r.verdict == "met"]
    exc_unknown = [r for r in results if r.kind == "exclusion" and r.verdict == "unknown"]
    failed = [r for r in inc if r.verdict == "not_met"]
    unknown = [r for r in inc if r.verdict == "unknown"]
    critical = [r for r in unknown if r.critical]
    coverage = sum(r.verdict == "met" for r in clinical) / len(clinical) if clinical else 0.5
    reasons: list[str] = []
    if exc_hits or failed:
        status = "ineligible"
        reasons += [f"excluded: {r.criterion} ({r.evidence})" for r in exc_hits]
        reasons += [f"not met: {r.criterion} ({r.evidence})" for r in failed]
    elif exc_unknown:
        status = "needs_review"  # the note shows part of an exclusion; never auto-recommend past it
    elif critical:
        status = "needs_review"  # a hard requirement (stage, biomarker, prior therapy...) the note does not confirm
    elif not unknown:
        status = "eligible"
    elif coverage >= 0.5:
        status = "likely_eligible"
    else:
        status = "needs_review"
    reasons += [f"check exclusion: {r.criterion} ({r.evidence})" for r in exc_unknown]
    reasons += [f"confirm requirement: {r.criterion} ({r.evidence})" for r in critical]
    reasons += [f"verify: {r.criterion}" for r in unknown if not r.critical and not is_administrative(r.criterion)]
    return status, coverage, reasons


class TrialMatcher:
    def __init__(self, trials: list[Trial] | None = None, llm: LLMClient | None = None, corpus: Corpus = "teaching",
                 cache: str | Path | bool | None = None):
        """`corpus="teaching"` (12 hand-written trials) or `"ctgov"` (the ClinicalTrials.gov snapshot).

        The ctgov index is persisted to the cache dir (TRIALMATCH_CACHE, default ~/.cache/trialmatch)."""
        self.corpus = corpus
        self.trials = list(trials or corpus_trials(corpus))
        if cache is None:
            cache = corpus == "ctgov"
        self.retriever = HybridRetriever(self.trials, cache=cache)
        self.llm = llm or LLMClient()
        self._by_id = {t.id: t for t in self.trials}

    def get(self, trial_id: str) -> Trial | None:
        return self._by_id.get(trial_id)

    def parse(self, note: str) -> PatientProfile:
        heuristic = parse_note(note)
        profile = self.llm.structured(PARSE_SYSTEM, note, PatientProfile, fallback=lambda: heuristic)
        return profile if profile is heuristic else merge_profiles(profile, heuristic)

    def assess(self, trial: Trial, patient: PatientProfile, note: str) -> CriteriaAssessment:
        def fallback() -> CriteriaAssessment:
            return CriteriaAssessment(
                results=[heuristic_assess(c, "inclusion", patient, note) for c in trial.inclusion]
                + [heuristic_assess(c, "exclusion", patient, note) for c in trial.exclusion]
            )

        prompt = (
            f"PATIENT NOTE:\n{note}\n\nPARSED PROFILE:\n{patient.model_dump_json()}\n\n"
            f"TRIAL {trial.id}: {trial.title}\nINCLUSION:\n"
            + "\n".join(f"- {c}" for c in trial.inclusion)
            + "\nEXCLUSION:\n"
            + "\n".join(f"- {c}" for c in trial.exclusion)
        )
        assessed = self.llm.structured(ASSESS_SYSTEM, prompt, CriteriaAssessment, fallback=fallback)
        # Safety rule, applied to heuristic *and* LLM verdicts alike (see gates.py)
        results = [apply_gate(r, note, patient) for r in assessed.results]
        if (t := title_gate(trial.title, note, patient)) is not None:
            results.append(t)
        return CriteriaAssessment(results=results)

    def match(self, note: str, k: int = 5, candidates: int | None = None) -> tuple[PatientProfile, list[TrialMatch]]:
        patient = self.parse(note)
        candidates = candidates or (8 if len(self.trials) <= 50 else 25)
        out: list[TrialMatch] = []
        for hit in self.retriever.search(build_query(note, patient), k=candidates):
            trial = hit.trial
            meta = {"phase": trial.phase, "source": trial.source, "url": _url(trial)}
            reasons = hard_filter(trial, patient)
            if reasons:  # hard filters short-circuit the (expensive) criterion assessment
                out.append(TrialMatch(trial_id=trial.id, title=trial.title, status="ineligible", score=0.0,
                                      retrieval_score=round(hit.score, 4), reasons=reasons, criteria=[], **meta))
                continue
            results = self.assess(trial, patient, note).results
            status, coverage, reasons = decide(results)
            if status != "ineligible" and not on_topic(trial, patient, [r for r in results if r.kind == "inclusion"]):
                continue  # primary diagnosis not supported by the note: retrieval noise, not a candidate
            score = 0.0 if status == "ineligible" else round(0.8 * coverage + 0.2 * min(hit.score * 30, 1.0), 3)
            out.append(TrialMatch(trial_id=trial.id, title=trial.title, status=status, score=score,
                                  retrieval_score=round(hit.score, 4), reasons=reasons, criteria=results, **meta))
        out.sort(key=lambda m: (ORDER[m.status], -m.score))
        return patient, out[:k]


def merge_profiles(llm: PatientProfile, heuristic: PatientProfile) -> PatientProfile:
    """LLM profile plus the lexicon's canonical concepts: an LLM writes "metastatic nsclc", the trial filters and
    phenotype checks need "non-small cell lung cancer". Lists are unioned; heuristic labs fill gaps only."""
    def union(a: list[str], b: list[str]) -> list[str]:
        return list(dict.fromkeys([*(x.lower() for x in a), *b]))

    return llm.model_copy(update={
        "age": llm.age if llm.age is not None else heuristic.age,
        "sex": llm.sex if llm.sex in ("male", "female") else heuristic.sex,
        "conditions": union(llm.conditions, heuristic.conditions),
        "history": union(llm.history, heuristic.history),
        "medications": union(llm.medications, heuristic.medications),
        "negated": union(llm.negated, heuristic.negated),
        "labs": {**heuristic.labs, **llm.labs},
    })


def _url(trial: Trial) -> str | None:
    return f"https://clinicaltrials.gov/study/{trial.id}" if trial.source == "ctgov" else None
