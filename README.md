# TrialMatch: Clinical Trial Matching with Hybrid RAG + LLM Criterion Reasoning

[![CI](https://github.com/krishnakm143/clinical-trial-matcher/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/clinical-trial-matcher/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> Paste a de-identified clinical note. Get back ranked clinical trials, with a **met / not met / unknown verdict and evidence for every inclusion and exclusion criterion**.

## Why this matters
Only a small fraction of eligible patients ever enrol in a clinical trial, and screening is largely manual. Coordinators read
each patient's chart against dozens of free-text criteria. TrialMatch automates the first pass and keeps it
**auditable**. Every recommendation shows which criteria it checked and what in the note supports each verdict, so a
human can verify it in seconds.

## Features
- **Hybrid retrieval**: BM25 + dense embeddings (MiniLM, or a dependency-free LSA fallback), fused with Reciprocal Rank Fusion
- **Clinical normalisation**: abbreviation expansion (T2DM, CKD, HFrEF…), negation detection ("denies…", "no history of…"), and drug-to-class mapping (apixaban → anticoagulant)
- **Deterministic hard filters** for age and sex run *before* any LLM call, which saves cost and removes a class of hallucination
- **Criterion-level reasoning** with Claude structured outputs (JSON-schema-validated Pydantic), plus a rule engine that parses numeric criteria ("HbA1c between 7.0% and 10.5%", "eGFR below 30")
- **Safety-first status logic**: any exclusion hit means `ineligible`; unknown inclusions mean `needs_review`, never silently eligible
- **Graceful degradation**: runs fully offline with no API key, and falls back per call on network errors or refusals
- FastAPI service, CLI, Docker, CI, and an evaluation harness

## Architecture
```mermaid
flowchart LR
    N[Clinical note] --> P[Profile extraction<br/>Claude structured output<br/>+ regex/negation fallback]
    P --> Q[Query builder]
    Q --> B[BM25]
    Q --> D[Dense encoder<br/>MiniLM / LSA]
    B --> R[RRF fusion]
    D --> R
    R --> H{Hard filters<br/>age, sex}
    H -- fail --> X[ineligible]
    H -- pass --> C[Criterion assessor<br/>LLM + numeric rule engine]
    C --> S[Status + score<br/>eligible / likely / review / ineligible]
    S --> API[FastAPI /match · CLI]
```

## Quickstart
```bash
pip install -e ".[dev]"
trialmatch match "58-year-old male with type 2 diabetes on metformin, HbA1c 8.4%, BMI 32, eGFR 78. No history of pancreatitis."
trialmatch eval
trialmatch serve           # http://localhost:8000/docs
```
With Claude (criterion reasoning by `claude-opus-5-5` via structured outputs):
```bash
export ANTHROPIC_API_KEY=...
trialmatch match "..."
```
Docker: `docker build -t trialmatch . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY trialmatch`

## API
```bash
curl -s localhost:8000/match -H 'content-type: application/json' -d '{
  "note": "66-year-old woman, type 2 diabetes with CKD stage 3b. eGFR 38, UACR 450 mg/g. On lisinopril and insulin. Not on dialysis.",
  "k": 4}'
```
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, LLM mode, dense backend |
| GET | `/trials`, `/trials/{id}` | registry |
| POST | `/match` | parsed profile + ranked matches with per-criterion evidence |

## Sample output
```
Patient: age=66 sex=female conditions=['type 2 diabetes', 'chronic kidney disease'] labs={'egfr': 38.0, 'uacr': 450.0}

[ELIGIBLE]  NCT-T2D-002  score=1.00  SGLT2 inhibitor for kidney protection in diabetic kidney disease
[LIKELY]    NCT-CKD-012  score=0.73  Low-protein diet coaching via AI dietitian in chronic kidney disease
            - verify: Smartphone access
[REVIEW]    NCT-T2D-001  score=0.39  Once-weekly GLP-1 agonist vs placebo in adults with type 2 diabetes
            - verify: HbA1c between 7.0% and 10.5%
[NO]        NCT-OB-009  score=0.00  Dual GIP/GLP-1 agonist for obesity without diabetes
            - excluded: Type 2 diabetes (note mentions 'type 2 diabetes')
```

## Evaluation
`trialmatch eval` runs the labelled synthetic cohort (`data/patients.json`: 12 patients, 12 trials). It includes deliberate
traps: an anticoagulant exclusion hidden behind a brand-name drug, type 1 vs type 2 diabetes, a VTE history, and sex-restricted trials.

| Metric (offline heuristic mode) | Value |
|---|---|
| Top-1 precision | 1.00 |
| Recall@3 of eligible trials | 1.00 |
| Safety (gold-ineligible pairs never recommended) | 1.00 |
| Retrieval recall@8 | 1.00 |
| Latency | ~2 ms / patient |

> Caveat: the cohort is small and was written by the author, so these numbers show the pipeline is wired correctly. They are not
> a clinical benchmark. The next step on the roadmap is to evaluate on TREC Clinical Trials 2021/2022 topics.

## Design decisions
- **Rules before LLM.** Age and sex are cheap, exact checks. Running them first removes about a third of the LLM calls and a whole class of errors.
- **Unknown ≠ eligible.** In a medical setting a false "eligible" costs far more than a false "needs review", so the status logic is deliberately asymmetric.
- **RRF over learned fusion.** RRF needs no training data and holds up when BM25 and dense scores sit on different scales.
- **Every LLM call has a typed fallback.** `LLMClient.structured(..., fallback=...)` returns the same Pydantic type either way, so downstream code never branches on the provider.

## Project structure
```
src/trialmatch/
  llm.py         Claude structured-output client with an offline fallback
  retrieval.py   BM25, dense encoder, RRF hybrid retriever
  parsing.py     note parser, negation, numeric criterion engine
  matcher.py     orchestration + status logic
  evaluate.py    metrics on the labelled cohort
  api.py · cli.py
data/            trials.json, patients.json (synthetic)
tests/           14 tests incl. API
```

## Roadmap
- [ ] ClinicalTrials.gov ingestion (API v2) and Qdrant vector store
- [ ] TREC CT benchmark and a cross-encoder re-ranker
- [ ] FHIR patient-bundle input
- [ ] Coordinator UI with one-click criterion overrides that feed an active-learning loop

*Not a medical device. For research and demonstration only. All data is synthetic.*
