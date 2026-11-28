# TrialMatch: Clinical Trial Matching with Hybrid RAG + LLM Criterion Reasoning

[![CI](https://github.com/krishnakm143/clinical-trial-matcher/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/clinical-trial-matcher/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> Paste a de-identified clinical note. Get back ranked, **currently recruiting ClinicalTrials.gov trials**, with a **met / not met / unknown verdict and evidence for every inclusion and exclusion criterion**.

## Why this matters
Only a small fraction of eligible patients ever enrol in a clinical trial, and screening is largely manual. Coordinators read
each patient's chart against dozens of free-text criteria. TrialMatch automates the first pass and keeps it
**auditable**. Every recommendation shows which criteria it checked and what in the note supports each verdict, so a
human can verify it in seconds.

## Features
- **Real registry data**: a ClinicalTrials.gov API v2 client (paging, retries with backoff, on-disk cache, record/replay fixtures) and an `ingest` command that turns 684 recruiting trials across 12 conditions into a compact local corpus
- **Eligibility-text parser** that copes with what the registry actually contains: `Inclusion Criteria:` / `Key Inclusion Criteria` / `INCLUSION:` headers, headers buried inside numbered lists, "Participants are eligible ... only if:" sentences, `*`/`-`/`•` bullets, `1.`/`a)`/`i)` numbering, nested lists, one-paragraph run-ons, markdown escapes (`\<`), withdrawal sections
- **Hybrid retrieval that scales**: precomputed sparse BM25 matrix + dense matrix (MiniLM, or a dependency-free LSA fallback) fused with Reciprocal Rank Fusion; the index is persisted to a cache dir and reloads in ~70 ms
- **Deterministic hard filters** for recruitment status, age, sex and mutually exclusive phenotypes (type 1 vs type 2 diabetes, HER2+ vs HER2-, ...) run *before* any criterion reasoning
- **Requirement gates**: hard requirements (stage, biomarker, prior therapy, acuity...) must be confirmed by the note before a trial is recommended
- **Criterion-level reasoning** with Groq or Claude structured outputs (JSON-schema-validated Pydantic), backed by a rule engine that reads registry thresholds: `HbA1c 7.0-10.5% (53-91 mmol/mol)`, `eGFR ≥ 30 mL/min/1.73m2`, `BMI ≥ 27 kg/m2`, `ECOG 0, 1 or 2`, `at least 18 years of age`, `no more than 9%`, eosinophils in cells/µL or ×10⁹/L
- **Clinical normalisation**: abbreviation expansion, clause-scoped negation ("denies…", "no history of…"), drug-to-class mapping (apixaban → anticoagulant, sitagliptin → DPP-4 inhibitor → glucose-lowering drug), "other than / except" handling
- **Safety-first status logic**: any exclusion hit means `ineligible`; a partially documented exclusion or unknown inclusions mean `needs_review`; an untracked threshold ("T2D for < 5 years") never counts as met
- **Graceful degradation**: runs fully offline with no API key, and falls back per call on network errors or refusals
- FastAPI service, CLI, Docker, CI, and an evaluation harness with author-labelled real-trial judgments

## Architecture
```mermaid
flowchart LR
    G[ClinicalTrials.gov API v2] -->|ingest: page, retry, cache| J[data/ctgov_trials.jsonl.gz<br/>parsed criteria]
    J --> IX[Index build<br/>sparse BM25 + dense matrix<br/>persisted to cache]
    N[Clinical note] --> P[Profile extraction<br/>LLM structured output<br/>+ lexicon/negation fallback]
    P --> Q[Query builder<br/>drops negated clauses]
    Q --> B[BM25]
    Q --> D[Dense encoder<br/>MiniLM / LSA]
    IX --> B
    IX --> D
    B --> R[RRF fusion]
    D --> R
    R --> H{Hard filters<br/>status, age, sex, phenotype}
    H -- fail --> X[ineligible]
    H -- pass --> C[Criterion assessor<br/>LLM + numeric rule engine]
    C --> S[Status + score<br/>eligible / likely / review / ineligible]
    S --> API[FastAPI /match · CLI]
```

## Quickstart
```bash
pip install -e ".[dev]"

# 1. ingest: pull recruiting trials (the repo already ships the 2026-11-27 snapshot, so this step is optional)
trialmatch ingest --conditions "type 2 diabetes,breast cancer,asthma" --per-condition 60
# 2. index: build and persist BM25 + dense matrices (otherwise built lazily on first match)
trialmatch index
# 3. match against the real corpus (default) or the 12-trial teaching set
trialmatch match "58-year-old male with type 2 diabetes on metformin, HbA1c 8.4%, BMI 32, eGFR 78. No history of pancreatitis."
trialmatch match --corpus teaching "..."

trialmatch eval            # teaching set, real-corpus dev set and held-out set
trialmatch serve           # http://localhost:8000/docs
```
`trialmatch ingest` with no `--conditions` reproduces the shipped snapshot (12 conditions × 60). `--status RECRUITING,ACTIVE_NOT_RECRUITING`
widens the status filter, `--record DIR` saves every API response as a replay fixture and `--replay DIR` runs fully offline from them.
The HTTP cache and index live under `TRIALMATCH_CACHE` (default `~/.cache/trialmatch`).

With an LLM (structured outputs; Groq is used first when both keys are set, `LLM_PROVIDER` overrides):
```bash
export GROQ_API_KEY=...        # free tier, openai/gpt-oss-120b; or ANTHROPIC_API_KEY for Claude. A local .env also works.
trialmatch match "..." --candidates 10   # each assessed candidate is one LLM call; free tiers rate-limit quickly
```
When a call fails or is rate-limited, that call falls back to the offline rules.

Docker: `docker build -t trialmatch . && docker run -p 8000:8000 -e GROQ_API_KEY trialmatch`

## Data
- **Source**: [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api) (`/studies`, API 2.0.5), condition search with `filter.overallStatus=RECRUITING`, fields: NCT id, brief title, conditions, keywords, phase, overall status, brief summary, eligibility module (criteria text, min/max age, sex, healthy volunteers) and site city/country.
- **Snapshot**: 2026-11-27 (registry data timestamp 2026-11-27T10:00). 684 unique recruiting trials, 4,612 inclusion and 6,187 exclusion criteria after parsing; 598 KB gzipped (`data/ctgov_trials.jsonl.gz`, first line is a metadata header). Contact e-mails or phone numbers that appear inside criteria text are redacted at ingest.
- **Counts by condition query** (60 requested each; a trial returned by several queries is counted once, under the first):

| Condition | Trials | Condition | Trials |
|---|---|---|---|
| type 2 diabetes | 60 | prostate cancer | 57 |
| obesity | 52 | non-small cell lung cancer | 56 |
| chronic kidney disease | 57 | asthma | 59 |
| heart failure | 58 | COPD | 47 |
| breast cancer | 59 | major depressive disorder | 59 |
| alzheimer disease | 60 | rheumatoid arthritis | 60 |

- **Teaching set**: the original 12 hand-written trials (`data/trials.json`) and 12 labelled patients (`data/patients.json`) are kept as a small, fully understood set for unit tests and demos (`corpus=teaching`).

## API
```bash
curl -s localhost:8000/match -H 'content-type: application/json' -d '{
  "note": "66-year-old woman, type 2 diabetes with CKD stage 3b. eGFR 38, UACR 450 mg/g. On lisinopril and insulin. Not on dialysis.",
  "k": 5, "corpus": "ctgov"}'
curl -s 'localhost:8000/trials/search?condition=asthma&limit=5'
```
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, corpus sizes, snapshot date, LLM mode, dense backend |
| GET | `/trials?corpus=ctgov&limit=50&offset=0` | paged registry listing (`corpus=teaching` for the 12 hand-written trials) |
| GET | `/trials/search?condition=...` | trials whose condition, conditions, keywords or title match; optional `status`, `corpus`, `limit` |
| GET | `/trials/{id}` | full record with parsed inclusion/exclusion lists (either corpus) |
| POST | `/match` | parsed profile + ranked matches with per-criterion evidence; searches the real corpus by default, `corpus=teaching\|ctgov` |

## Sample output (real corpus, offline heuristic mode)
```
Patient: age=66 sex=female conditions=['type 2 diabetes', 'chronic kidney disease'] labs={'egfr': 38.0, 'uacr': 450.0}

[ELIGIBLE]  NCT03595267  score=0.96  Kidney Check: Diabetes, Blood Pressure & Kidney Health Checks & Care in Indigenous Communi
[LIKELY]    NCT07804316  score=0.94  Fostering Self-Empowerment in CKD Patients Through Food Choice Mapping
[LIKELY]    NCT07835828  score=0.68  Optimised Cardiovascular and Renal Protection in Patients With Chronic Kidney Disease and
            - verify: Established cardiovascular disease, including prior acute coronary syndrome, ...
[LIKELY]    NCT04330729  score=0.68  The Effect of Salicylate on Platelet Function in CKD (Chronic Kidney Disease) Patients Tre
            - verify: indication for treatment with Erythropoiesis-stimulating agents (ESA)
```
The fourth hit shows the system's typical error: that trial needs CKD stage 5 or dialysis, and the stage wording
("Chronic hemodialysis, peritoneal dialysis or CKD 5 treated conservatively") is not something the rule engine reads.
It says `likely`, not `eligible`, and lists what to verify, but a coordinator still has to read it.

## Evaluation
`trialmatch eval` reports a teaching-set row, a real-corpus row (dev notes) and a held-out row.

**Teaching set** (12 hand-written trials × 12 synthetic patients, with deliberate traps: an anticoagulant behind a brand name,
type 1 vs type 2 diabetes, a VTE history, sex-restricted trials). This checks that the pipeline is wired correctly.

| Metric (offline heuristic mode) | Value |
|---|---|
| Top-1 precision | 1.00 |
| Recall@3 of eligible trials | 1.00 |
| Safety (gold-ineligible pairs never recommended) | 1.00 |
| Retrieval recall@8 | 1.00 |

**Real corpus** (684 ClinicalTrials.gov trials × 30 synthetic patient notes, `data/eval/`). Offline heuristic mode, LSA dense
backend. Full output: `data/eval/results.json`.

| Retrieval (top-10, query = note minus negated clauses) | nDCG@10 | Recall@10 | Recall@10 (grade 2) | P@5 |
|---|---|---|---|---|
| BM25 | 0.820 | 0.461 | 0.556 | 0.987 |
| Dense (LSA) | 0.814 | 0.467 | 0.533 | 0.960 |
| Hybrid (RRF) | 0.820 | 0.463 | **0.575** | 0.980 |

Recall@10 is computed against everything judged relevant in the pool, which averages ~21 trials per patient, so the best
possible recall@10 is 0.48. The three retrievers are close to that ceiling and close to each other. On a corpus that is
already split by condition, topical retrieval is the easy part.

### Eligibility: the safety fix, measured before and after

The first version matched the disease and ignored the rest of the sentence: 26% of its recommendations on the 30 notes above
were trials the patient clearly could not join. Most were *disease setting* (metastatic-only trials offered to early-stage
patients), *biomarker* or *treatment-history* requirements, and a missing "lactation" synonym.

The fix is a **requirement gate** (`gates.py`) applied to every inclusion verdict, heuristic or LLM, and to the trial title.
For each hard requirement (setting, recency of diagnosis, biomarker or histology, prior or no prior therapy, planned
treatment, current admission or stability, NYHA / CKD / GOLD stage, disease activity, CDR, metastatic site) the note must
confirm it. A contradiction means `not_met`; silence means `needs_review`. The gate can only downgrade.

Protocol, to avoid tuning on the test set: the 30 original notes became the **dev set**; the gates were written against
their errors and then frozen; 20 **new notes** (`heldout_patients.json`) were written, their hybrid top-10 pairs labelled,
and the matcher run on them once.

| Offline heuristic mode, top 10 per patient | Dev before | Dev after | Held-out, no gates | **Held-out, with gates** |
|---|---|---|---|---|
| Recommended (`eligible` + `likely_eligible`) | 141 | 90 | 84 | **60** |
| **Unsafe rate** (recommended but gold *ineligible*) | 0.26 | 0.00 | 0.31 | **0.15** |
| Precision: gold *eligible* | 0.40 | 0.59 | 0.37 | **0.50** |
| Gold *eligible* or *unknown* | 0.75 | 1.00 | 0.69 | **0.85** |
| Gold-eligible pairs recommended (coverage) | 0.61 | 0.57 | 0.60 | **0.58** |

**What this says.**
- The gates halve the unsafe rate on unseen notes (0.31 → 0.15) and cost little coverage (0.60 → 0.58).
- **The dev result of 0.00 does not generalise.** It is what tuning against known errors looks like. Quote 0.15.
- 9 of 60 held-out recommendations are still trials the patient cannot join. This is decision support that needs human
  review, not an eligibility decision.
- Nothing has been changed in response to the held-out errors.

How the held-out columns were labelled: the first run used labels for the hybrid top-10 only, and 31 of its 60
recommendations fell outside that pool (on the judged 29, 3 were unsafe). Those and the extra recommendations of the
no-gates run (45 pairs) were then labelled in one list sorted by patient, without statuses or which run produced them,
but after the run (`heldout_labels_posthoc.tsv`). "No gates" is an ablation of the same code with `gates.py` switched off.
The held-out notes and labels were written by the same (AI-assisted) author as the gates, so this is not an independent
test. Full output: `heldout_results_full.json`, `heldout_ablation_no_gates_full.json`.

The LLM path (Groq or Claude) has **not** been evaluated on either set.

### Labelling protocol
- **Patients**: 30 synthetic notes (2-3 per condition, `data/eval/ctgov_patients.json`) written before the candidate pools
  were inspected. They include traps: a 13-year-old with asthma, a man with breast cancer, a patient on dialysis, warfarin
  with Alzheimer's, a breastfeeding patient with depression, EGFR-mutant vs EGFR-negative NSCLC. No real patients.
- **Pool**: per patient, the union of the top-15 from BM25, dense and hybrid plus every trial the matcher recommended
  (`trialmatch pool` → `data/eval/ctgov_pool.jsonl`, 665 pairs). Pairs were shown sorted by NCT id, with no retriever or
  system information.
- **Relevance (all 665 pairs)**, judged from title, conditions, summary and structured age/sex: **2** = the trial studies the
  patient's condition and the described population and setting plausibly fit; **1** = same or closely related condition,
  but a different subpopulation or setting (stage, line of therapy, acute vs chronic, age or sex outside the limits); **0** = not relevant.
  Result: 270 × 2, 365 × 1, 30 × 0.
- **Eligibility (250 pairs)**: every recommended pair, plus every grade-2 pair in the hybrid top 10. Judged by reading the
  trial's parsed inclusion criteria and the exclusion criteria relevant to the note. **eligible** = nothing in the note violates a
  criterion and every disease-defining inclusion (diagnosis, subtype, stage or line, key lab thresholds) is supported;
  routine screening items (consent, contraception, organ-function labs not reported, site or language) are ignored.
  **ineligible** = at least one criterion is clearly violated by the note. **unknown** = no violation, but a disease-defining
  item (biomarker, questionnaire score, treatment history, timing) is not in the note. Result: 93 eligible, 60 ineligible,
  97 unknown. A one-line rationale is stored for every non-eligible label (`data/eval/ctgov_qrels.jsonl`).
- **Caveats, stated plainly**: one author wrote the notes and assigned every label, with no second annotator and no
  agreement statistics. The set is small (30 patients). Labels use only the note (no chart). Eligibility labels exist only
  for recommended pairs and grade-2 top-10 pairs, so "gold-ineligible recommended rate" has a denominator skewed towards
  recommended trials. Read the unsafe rate and the precision instead. Three recommendations that appeared after a final
  parser fix were labelled afterwards. Retrieval metrics are pool-based and inherit the usual pooling bias. This is a
  sanity check on real data, not a clinical benchmark. TREC Clinical Trials 2021/2022 remains the next step.

## Design decisions
- **Rules before LLM.** Status, age, sex and phenotype checks are cheap and exact. Running them first removes a large share of LLM calls and a whole class of errors.
- **Unknown ≠ eligible.** In a medical setting a false "eligible" costs far more than a false "needs review", so the status logic is deliberately asymmetric. A half-documented exclusion forces `needs_review`, and a criterion with a threshold the engine cannot check is never `met`.
- **Exclusion text stays out of the index.** A note that says "no pancreatitis" should not retrieve trials that exclude pancreatitis. Negated clauses are also dropped from the query.
- **RRF over learned fusion.** RRF needs no training data and holds up when BM25 and dense scores sit on different scales.
- **Plain-array index cache.** The LSA transform is reimplemented from stored arrays (vocabulary, idf, SVD components), so the persisted index is an `.npz` keyed by a corpus fingerprint, with no pickle.
- **Every LLM call has a typed fallback.** `LLMClient.structured(..., fallback=...)` returns the same Pydantic type either way, so downstream code never branches on the provider.

## Project structure
```
src/trialmatch/
  ctgov.py       ClinicalTrials.gov v2 client, eligibility parser, ingest, corpus I/O
  llm.py         Groq / Claude structured-output client with an offline fallback
  gates.py       requirement gates (the safety rule on top of every verdict)
  retrieval.py   sparse BM25, dense encoder, RRF hybrid retriever, persisted index
  parsing.py     note parser, clinical lexicon, negation, numeric criterion engine
  matcher.py     orchestration, hard filters, status logic
  evaluate.py    teaching-set metrics, pooling, real-corpus retrieval + eligibility metrics
  api.py · cli.py
data/            ctgov_trials.jsonl.gz (real snapshot), trials.json + patients.json (teaching set)
data/eval/       ctgov_patients.json, ctgov_pool.jsonl, ctgov_qrels.jsonl, results.json
tests/           124 offline tests; fixtures/ holds recorded real API responses and eligibility texts
```

## Roadmap
- [x] ClinicalTrials.gov ingestion (API v2)
- [x] Stage/setting, biomarker and treatment-history requirement gates, with a held-out test
- [ ] Evaluate the LLM criterion path (Groq, Claude) on both sets; reduce the 0.15 held-out unsafe rate on a new test set
- [ ] Second annotator and agreement statistics; TREC CT 2021/2022 benchmark and a cross-encoder re-ranker
- [ ] Qdrant vector store for larger snapshots; FHIR patient-bundle input
- [ ] Coordinator UI with one-click criterion overrides that feed an active-learning loop

*Not a medical device. For research and demonstration only. Patient notes are synthetic; trial records are public ClinicalTrials.gov data and may have changed since the snapshot date.*
