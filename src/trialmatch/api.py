"""FastAPI service: POST /match returns ranked trials with criterion-level evidence."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import __version__
from .matcher import MAX_NOTE_CHARS, TrialMatcher, corpus_trials, ctgov_meta, trial_concepts
from .models import PatientProfile, Trial, TrialMatch

DEMO_PAGE = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="TrialMatch", version=__version__,
              description="Clinical trial matching with hybrid retrieval and LLM criterion reasoning.")
CorpusName = Literal["teaching", "ctgov"]


@lru_cache(maxsize=2)
def get_matcher(corpus: CorpusName = "ctgov") -> TrialMatcher:
    return TrialMatcher(corpus=corpus)


def _corpus(corpus: CorpusName) -> tuple[Trial, ...]:
    try:
        return corpus_trials(corpus)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    note: str = Field(..., min_length=20, max_length=MAX_NOTE_CHARS, description="Free-text clinical note (de-identified)")
    k: int = Field(5, ge=1, le=20)
    corpus: CorpusName = Field("ctgov", description="ctgov = ClinicalTrials.gov snapshot, teaching = 12 hand-written trials")

    @field_validator("note")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 20:
            raise ValueError("note must contain at least 20 non-blank characters")
        return v


class MatchResponse(BaseModel):
    mode: str
    corpus: CorpusName
    patient: PatientProfile
    matches: list[TrialMatch]
    conflicts: list[str] = Field(default_factory=list, description="The note contradicts itself; nothing is auto-recommended")
    warnings: list[str] = Field(default_factory=list, description="Values ignored as implausible, relatives' history, ...")
    disclaimer: str = "Not a medical device. Research and demonstration only; every match needs review by a qualified person."


class TrialSummary(BaseModel):
    id: str
    title: str
    condition: str
    phase: str
    status: str
    min_age: int
    max_age: int
    sex: str
    n_inclusion: int
    n_exclusion: int
    url: str | None = None


def _summary(t: Trial) -> TrialSummary:
    return TrialSummary(id=t.id, title=t.title, condition=t.condition, phase=t.phase, status=t.status, min_age=t.min_age,
                        max_age=t.max_age, sex=t.sex, n_inclusion=len(t.inclusion), n_exclusion=len(t.exclusion),
                        url=f"https://clinicaltrials.gov/study/{t.id}" if t.source == "ctgov" else None)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo() -> HTMLResponse:
    """Single-page demo: paste a note, see the parsed profile, ranked trials and per-criterion evidence."""
    return HTMLResponse(DEMO_PAGE.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    meta = ctgov_meta()
    return {"status": "ok", "version": __version__, "corpora": {"teaching": len(corpus_trials("teaching")),
            "ctgov": meta.get("n_trials", 0)}, "ctgov_snapshot": meta.get("snapshot_date"),
            "llm": get_matcher("teaching").llm.mode, "dense": get_matcher("teaching").retriever.encoder.backend}


@app.get("/trials", response_model=list[TrialSummary])
def trials(corpus: CorpusName = "ctgov", limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> list[TrialSummary]:
    return [_summary(t) for t in _corpus(corpus)[offset: offset + limit]]


@app.get("/trials/search", response_model=list[TrialSummary])
def search_trials(condition: str = Query(..., min_length=2), corpus: CorpusName = "ctgov",
                  status: str | None = Query(None, description="e.g. RECRUITING"), limit: int = Query(20, ge=1, le=200)) -> list[TrialSummary]:
    """Trials whose condition, conditions list, keywords or title match `condition` (case-insensitive)."""
    q = condition.strip().lower()
    hits = []
    for t in _corpus(corpus):
        if status and t.status != status.upper():
            continue
        fields = [t.condition, *t.query_conditions, *t.conditions, *t.keywords, t.title]
        if any(q in f.lower() for f in fields) or q in " ".join(trial_concepts(t)):
            hits.append(t)
    return [_summary(t) for t in hits[:limit]]


@app.get("/trials/{trial_id}", response_model=Trial)
def trial(trial_id: str) -> Trial:
    for corpus in ("teaching", "ctgov"):
        try:
            found = next((t for t in corpus_trials(corpus) if t.id == trial_id), None)
        except FileNotFoundError:
            continue
        if found:
            return found
    raise HTTPException(404, f"unknown trial {trial_id}")


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest) -> MatchResponse:
    _corpus(req.corpus)
    m = get_matcher(req.corpus)
    try:
        report = m.match_report(req.note, k=req.k)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return MatchResponse(mode=m.llm.mode, corpus=req.corpus, patient=report.patient, matches=report.matches,
                         conflicts=report.conflicts, warnings=report.warnings)
