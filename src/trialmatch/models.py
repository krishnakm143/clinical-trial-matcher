from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Trial(BaseModel):
    id: str
    title: str
    condition: str
    phase: str
    min_age: int
    max_age: int
    sex: Literal["all", "female", "male"]
    summary: str
    inclusion: list[str]
    exclusion: list[str]
    # Registry metadata (populated for ClinicalTrials.gov records; defaults keep the teaching set terse).
    source: Literal["teaching", "ctgov"] = "teaching"
    status: str = "RECRUITING"
    conditions: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    healthy_volunteers: bool = False
    locations: list[str] = Field(default_factory=list)
    n_locations: int = 0
    query_conditions: list[str] = Field(default_factory=list)

    def document(self, max_inclusion_chars: int = 1500) -> str:
        """Text indexed for retrieval: what the trial is about + who it wants (exclusions are left out on purpose:
        a note that says "no pancreatitis" should not pull trials that exclude pancreatitis)."""
        inclusion, used = [], 0
        for c in self.inclusion:
            if used > max_inclusion_chars:
                break
            inclusion.append(c)
            used += len(c)
        return " ".join([self.title, self.condition, *self.conditions, *self.keywords, self.summary, *inclusion])


class PatientProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: int | None = None
    sex: Literal["female", "male", "unknown"] = "unknown"
    conditions: list[str] = Field(default_factory=list, description="Active diagnoses, lower case")
    history: list[str] = Field(default_factory=list, description="Past conditions/events, lower case")
    medications: list[str] = Field(default_factory=list)
    labs: dict[str, float] = Field(default_factory=dict, description="e.g. hba1c, egfr, bmi, ef, phq9, mmse, ecog, fev1, psa")
    negated: list[str] = Field(default_factory=list, description="Things the note explicitly rules out")


Verdict = Literal["met", "not_met", "unknown"]


class CriterionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    criterion: str
    kind: Literal["inclusion", "exclusion"]
    verdict: Verdict
    evidence: str
    # Set by the requirement gate (never trusted from the LLM): an unknown that blocks any recommendation.
    critical: bool = False


class CriteriaAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[CriterionResult]


class TrialMatch(BaseModel):
    trial_id: str
    title: str
    status: Literal["eligible", "likely_eligible", "needs_review", "ineligible"]
    score: float
    retrieval_score: float
    reasons: list[str]
    criteria: list[CriterionResult]
    phase: str | None = None
    source: Literal["teaching", "ctgov"] = "teaching"
    url: str | None = None


class MatchReport(BaseModel):
    """Everything `TrialMatcher.match_report` returns: the profile, ranked trials and what the parser noticed."""
    patient: PatientProfile
    matches: list[TrialMatch]
    conflicts: list[str] = Field(default_factory=list, description="The note contradicts itself; nothing is auto-recommended")
    warnings: list[str] = Field(default_factory=list, description="Values ignored as implausible, relatives' history, ...")
