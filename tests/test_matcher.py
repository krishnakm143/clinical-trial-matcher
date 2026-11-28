import json

import pytest
from fastapi.testclient import TestClient

from trialmatch import TrialMatcher, load_trials
from trialmatch.api import app
from trialmatch.evaluate import evaluate
from trialmatch.llm import _strict_schema
from trialmatch.models import CriteriaAssessment, PatientProfile
from trialmatch.parsing import heuristic_assess, parse_note
from trialmatch.retrieval import BM25, HybridRetriever, tokenize


@pytest.fixture(scope="module")
def matcher():
    return TrialMatcher(corpus="teaching")


def test_tokenize_expands_clinical_abbreviations():
    assert "kidney" in tokenize("Known CKD stage 3")
    assert tokenize("T2DM")[:3] == ["type", "2", "diabetes"]


def test_bm25_prefers_matching_doc():
    bm = BM25([tokenize("asthma eosinophils"), tokenize("prostate cancer psma")])
    s = bm.scores(tokenize("psma prostate"))
    assert s[1] > s[0]


def test_hybrid_retriever_finds_condition():
    hits = HybridRetriever(list(load_trials())).search("severe eosinophilic asthma exacerbations", k=3)
    assert hits[0].trial.id == "NCT-AST-006"


def test_parse_note_extracts_demographics_labs_and_negations():
    p = parse_note("58-year-old male, HbA1c 8.4%, eGFR 78, BMI 32. No history of pancreatitis.")
    assert (p.age, p.sex) == (58, "male")
    assert p.labs == {"hba1c": 8.4, "egfr": 78.0, "bmi": 32.0}
    assert "pancreatitis" not in p.conditions
    assert any("pancreatitis" in n for n in p.negated)


@pytest.mark.parametrize(
    "criterion,kind,labs,expected",
    [
        ("HbA1c between 7.0% and 10.5%", "inclusion", {"hba1c": 8.0}, "met"),
        ("HbA1c between 7.0% and 10.5%", "inclusion", {"hba1c": 11.2}, "not_met"),
        ("eGFR below 30", "exclusion", {"egfr": 22}, "met"),
        ("BMI 30 or greater", "inclusion", {"bmi": 29.5}, "not_met"),
        ("Ejection fraction 40% or less", "inclusion", {"ef": 35}, "met"),
    ],
)
def test_numeric_criteria(criterion, kind, labs, expected):
    patient = PatientProfile(labs=labs)
    assert heuristic_assess(criterion, kind, patient, "").verdict == expected


def test_drug_class_triggers_exclusion(matcher):
    note = "71-year-old man with mild cognitive impairment, amyloid positive PET, MMSE 24. Takes apixaban."
    _, matches = matcher.match(note)
    alz = next(m for m in matches if m.trial_id == "NCT-ALZ-005")
    assert alz.status == "ineligible"
    assert any("Anticoagulant" in r for r in alz.reasons)


def test_sex_hard_filter(matcher):
    _, matches = matcher.match("60-year-old female with metastatic castration-resistant prostate cancer, PSMA positive")
    pc = [m for m in matches if m.trial_id == "NCT-PC-010"]
    assert not pc or pc[0].status == "ineligible"


def test_eval_meets_quality_bar(matcher):
    m = evaluate(matcher)
    assert m["safety"] == 1.0
    assert m["top1_precision"] >= 0.9 and m["recall@3"] >= 0.9


def test_strict_schema_closes_objects():
    schema = _strict_schema(CriteriaAssessment)
    assert json.dumps(schema).count('"additionalProperties": false') >= 2


def test_api_roundtrip_teaching_corpus():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/trials", params={"corpus": "teaching"}).json()) == 12
    assert client.get("/trials/NOPE").status_code == 404
    r = client.post("/match", json={"corpus": "teaching",
                                    "note": "34-year-old woman with severe asthma, blood eosinophils 450, "
                                            "high-dose inhaled corticosteroid, two exacerbations last year. Never smoker."})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "offline-heuristic"
    assert body["corpus"] == "teaching"
    assert body["matches"][0]["trial_id"] == "NCT-AST-006"
    assert client.post("/match", json={"note": "short"}).status_code == 422
