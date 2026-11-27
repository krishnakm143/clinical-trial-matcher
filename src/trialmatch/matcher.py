"""End-to-end matcher: parse note -> hybrid retrieve -> hard filters -> criterion-level LLM assessment -> rank."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .llm import LLMClient
from .models import CriteriaAssessment, PatientProfile, Trial, TrialMatch
from .parsing import heuristic_assess, parse_note
from .retrieval import HybridRetriever

DATA = Path(__file__).resolve().parents[2] / "data"

PARSE_SYSTEM = (
    "You are a clinical research coordinator. Extract a structured patient profile from the note. "
    "Lower-case all terms. Put explicitly ruled-out conditions in `negated`. Use lab keys: "
    "hba1c, egfr, bmi, ef, phq9, mmse, eosinophils, uacr. Never infer facts that are not stated."
)
ASSESS_SYSTEM = (
    "You screen patients for clinical trials. For each criterion decide met / not_met / unknown strictly "
    "from the note. For exclusion criteria, 'met' means the patient HAS the excluding condition. "
    "Use 'unknown' when the note is silent on an inclusion criterion. Quote the note in `evidence`."
)


@lru_cache(maxsize=1)
def load_trials(path: str | None = None) -> tuple[Trial, ...]:
    raw = json.loads(Path(path or DATA / "trials.json").read_text())
    return tuple(Trial.model_validate(t) for t in raw)


class TrialMatcher:
    def __init__(self, trials: list[Trial] | None = None, llm: LLMClient | None = None):
        self.trials = list(trials or load_trials())
        self.retriever = HybridRetriever(self.trials)
        self.llm = llm or LLMClient()

    def parse(self, note: str) -> PatientProfile:
        heuristic = parse_note(note)
        return self.llm.structured(PARSE_SYSTEM, note, PatientProfile, fallback=lambda: heuristic)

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
        return self.llm.structured(ASSESS_SYSTEM, prompt, CriteriaAssessment, fallback=fallback)

    def match(self, note: str, k: int = 5, candidates: int = 8) -> tuple[PatientProfile, list[TrialMatch]]:
        patient = self.parse(note)
        query = " ".join([note, *patient.conditions])
        out: list[TrialMatch] = []
        for hit in self.retriever.search(query, k=candidates):
            trial = hit.trial
            reasons: list[str] = []
            if patient.age is not None and not (trial.min_age <= patient.age <= trial.max_age):
                reasons.append(f"age {patient.age} outside {trial.min_age}-{trial.max_age}")
            if trial.sex != "all" and patient.sex not in (trial.sex, "unknown"):
                reasons.append(f"trial enrolls {trial.sex} participants only")
            if reasons:  # hard filters short-circuit the (expensive) LLM call
                out.append(TrialMatch(trial_id=trial.id, title=trial.title, status="ineligible", score=0.0,
                                      retrieval_score=hit.score, reasons=reasons, criteria=[]))
                continue
            results = self.assess(trial, patient, note).results
            inc = [r for r in results if r.kind == "inclusion"]
            exc_hits = [r for r in results if r.kind == "exclusion" and r.verdict == "met"]
            met = sum(r.verdict == "met" for r in inc)
            failed = [r for r in inc if r.verdict == "not_met"]
            unknown = [r for r in inc if r.verdict == "unknown"]
            coverage = met / max(len(inc), 1)
            if exc_hits or failed:
                status = "ineligible"
                reasons += [f"excluded: {r.criterion} ({r.evidence})" for r in exc_hits]
                reasons += [f"not met: {r.criterion} ({r.evidence})" for r in failed]
            elif not unknown:
                status = "eligible"
            elif coverage >= 0.5:
                status = "likely_eligible"
            else:
                status = "needs_review"
            reasons += [f"verify: {r.criterion}" for r in unknown]
            on_topic = trial.condition in " ".join(patient.conditions) or (inc and inc[0].verdict == "met")
            if status != "ineligible" and not on_topic:
                continue  # primary diagnosis not supported by the note: retrieval noise, not a candidate
            score = 0.0 if status == "ineligible" else round(0.8 * coverage + 0.2 * min(hit.score * 30, 1.0), 3)
            out.append(TrialMatch(trial_id=trial.id, title=trial.title, status=status, score=score,
                                  retrieval_score=round(hit.score, 4), reasons=reasons, criteria=results))
        order = {"eligible": 0, "likely_eligible": 1, "needs_review": 2, "ineligible": 3}
        out.sort(key=lambda m: (order[m.status], -m.score))
        return patient, out[:k]
