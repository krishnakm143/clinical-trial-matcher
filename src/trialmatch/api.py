"""FastAPI service: POST /match returns ranked trials with criterion-level evidence."""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .matcher import TrialMatcher, load_trials
from .models import PatientProfile, Trial, TrialMatch

app = FastAPI(title="TrialMatch", version=__version__,
              description="Clinical trial matching with hybrid retrieval and LLM criterion reasoning.")


@lru_cache(maxsize=1)
def get_matcher() -> TrialMatcher:
    return TrialMatcher()


class MatchRequest(BaseModel):
    note: str = Field(..., min_length=20, description="Free-text clinical note (de-identified)")
    k: int = Field(5, ge=1, le=20)


class MatchResponse(BaseModel):
    mode: str
    patient: PatientProfile
    matches: list[TrialMatch]


@app.get("/health")
def health() -> dict:
    m = get_matcher()
    return {"status": "ok", "trials": len(m.trials), "llm": m.llm.mode, "dense": m.retriever.encoder.backend}


@app.get("/trials", response_model=list[Trial])
def trials() -> list[Trial]:
    return list(load_trials())


@app.get("/trials/{trial_id}", response_model=Trial)
def trial(trial_id: str) -> Trial:
    for t in load_trials():
        if t.id == trial_id:
            return t
    raise HTTPException(404, f"unknown trial {trial_id}")


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest) -> MatchResponse:
    m = get_matcher()
    patient, matches = m.match(req.note, k=req.k)
    return MatchResponse(mode=m.llm.mode, patient=patient, matches=matches)
