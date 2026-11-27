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

    def document(self) -> str:
        return " ".join([self.title, self.condition, self.summary, *self.inclusion])


class PatientProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: int | None = None
    sex: Literal["female", "male", "unknown"] = "unknown"
    conditions: list[str] = Field(default_factory=list, description="Active diagnoses, lower case")
    history: list[str] = Field(default_factory=list, description="Past conditions/events, lower case")
    medications: list[str] = Field(default_factory=list)
    labs: dict[str, float] = Field(default_factory=dict, description="e.g. hba1c, egfr, bmi, ef, phq9, mmse")
    negated: list[str] = Field(default_factory=list, description="Things the note explicitly rules out")


Verdict = Literal["met", "not_met", "unknown"]


class CriterionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    criterion: str
    kind: Literal["inclusion", "exclusion"]
    verdict: Verdict
    evidence: str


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
