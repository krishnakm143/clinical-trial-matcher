"""Index persistence, the extended criterion engine on real-style text, the real corpus and the API."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from trialmatch.api import app
from trialmatch.evaluate import evaluate_ctgov, load_qrels, ndcg_at_k
from trialmatch.matcher import ctgov_meta, decide, load_ctgov
from trialmatch.models import CriterionResult, PatientProfile
from trialmatch.parsing import heuristic_assess, parse_note
from trialmatch.retrieval import BM25, HybridRetriever, tokenize

T2D = "61-year-old man with type 2 diabetes on metformin 1000 mg twice daily. HbA1c 8.9%, BMI 33.5, eGFR 72. Not on insulin."


# -- index ----------------------------------------------------------------------------------------
def test_sparse_bm25_matches_reference_formula():
    docs = [tokenize(t) for t in ["asthma eosinophils asthma", "prostate cancer psma", "asthma copd overlap"]]
    bm = BM25(docs)
    q = tokenize("asthma psma")
    n, avgdl = len(docs), sum(map(len, docs)) / len(docs)
    for i, d in enumerate(docs):
        ref = 0.0
        for t in q:
            tf, df = d.count(t), sum(t in x for x in docs)
            if tf:
                idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
                ref += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(d) / avgdl))
        assert bm.scores(q)[i] == pytest.approx(ref)


def test_index_persists_and_reloads(tmp_path):
    trials = list(load_ctgov())[:80]
    built = HybridRetriever(trials, cache=tmp_path)
    assert not built.loaded_from_cache and built.index_path.exists()
    loaded = HybridRetriever(trials, cache=tmp_path)
    assert loaded.loaded_from_cache
    q = "severe eosinophilic asthma with exacerbations"
    for method in ("bm25", "dense", "hybrid"):
        assert [h.trial.id for h in built.search(q, 10, method)] == [h.trial.id for h in loaded.search(q, 10, method)]
    other = HybridRetriever(trials[:40], cache=tmp_path)  # different corpus -> different fingerprint -> rebuilt
    assert not other.loaded_from_cache and other.index_path != built.index_path


def test_corrupt_cache_is_rebuilt(tmp_path):
    trials = list(load_ctgov())[:30]
    r = HybridRetriever(trials, cache=tmp_path)
    r.index_path.write_bytes(b"not an npz")
    again = HybridRetriever(trials, cache=tmp_path)
    assert not again.loaded_from_cache and len(again.search("asthma", 3)) == 3


# -- criterion engine on registry phrasing ----------------------------------------------------------
@pytest.mark.parametrize("criterion,kind,labs,age,expected", [
    ("HbA1c ≥7.0% and ≤10.5% at screening", "inclusion", {"hba1c": 8.0}, None, "met"),
    ("HbA1c 7.0-10.5% (53-91 mmol/mol)", "inclusion", {"hba1c": 11.0}, None, "not_met"),
    ("HbA1c ≥ 53 mmol/mol", "inclusion", {"hba1c": 6.5}, None, "not_met"),
    ("HbA1c no more than 9%", "inclusion", {"hba1c": 9.4}, None, "not_met"),
    ("eGFR \\<30 ml/min/1.73 m2", "exclusion", {"egfr": 45}, None, "not_met"),
    ("eGFR ≥ 30 mL/min/1.73m2", "inclusion", {"egfr": 45}, None, "met"),
    ("Estimated glomerular filtration rate (eGFR) of at least 25 and no more than 75 mL/min/1.73 m^2", "inclusion", {"egfr": 80}, None, "not_met"),
    ("Body mass index (BMI) between 25 and 40 kg/m2", "inclusion", {"bmi": 31}, None, "met"),
    ("BMI ≥ 30 kg/m2, or ≥ 27 kg/m2 with at least one comorbidity", "inclusion", {"bmi": 26}, None, "not_met"),
    ("ECOG performance status of 0 or 1", "inclusion", {"ecog": 2}, None, "not_met"),
    ("ECOG 0, 1, or 2", "inclusion", {"ecog": 2}, None, "met"),
    ("LVEF ≤ 40%", "inclusion", {"ef": 35}, None, "met"),
    ("Blood eosinophil count ≥300 cells/µL", "inclusion", {"eosinophils": 450}, None, "met"),
    ("eosinophils ≥ 0.3 x 10^9/L", "inclusion", {"eosinophils": 250}, None, "not_met"),
    ("Age ≥ 18 years", "inclusion", {}, 70, "met"),
    ("Aged 18 to 65 years", "inclusion", {}, 70, "not_met"),
    ("18 years of age or older", "inclusion", {}, 17, "not_met"),
    ("Post-bronchodilator FEV1/FVC < 0.70", "inclusion", {"fev1_fvc": 0.55}, None, "met"),
])
def test_numeric_registry_phrasing(criterion, kind, labs, age, expected):
    assert heuristic_assess(criterion, kind, PatientProfile(labs=labs, age=age), "").verdict == expected


def test_egfr_gene_is_not_kidney_function():
    p = parse_note("64-year-old woman with NSCLC harboring an EGFR exon 19 deletion. eGFR 65.")
    assert p.labs["egfr"] == 65.0
    assert heuristic_assess("EGFR mutation positive", "inclusion", p, "").evidence != "egfr=65 vs >=0"


def test_untracked_threshold_needs_review():
    p = parse_note(T2D)
    r = heuristic_assess("Diagnosed with T2DM with a duration of less than 5 years", "inclusion", p, T2D)
    assert r.verdict == "unknown"  # diagnosis matches, the duration threshold is not something we can check


def test_negated_inclusion_and_drug_class():
    p = parse_note(T2D)
    assert heuristic_assess("No use of antihyperglycemic drugs", "inclusion", p, T2D).verdict == "not_met"
    assert heuristic_assess("Use of exogenous insulin", "exclusion", p, T2D).verdict == "not_met"
    assert heuristic_assess("Type 1 diabetes", "exclusion", p, T2D).verdict == "not_met"


def test_exception_clause_and_qualified_exclusion():
    note = "52-year-old woman with metastatic HR-positive breast cancer. No brain metastases."
    p = parse_note(note)
    assert heuristic_assess("History of another malignancy other than breast cancer", "exclusion", p, note).verdict == "not_met"
    hf = "70-year-old man with heart failure, NYHA class II."
    r = heuristic_assess("NYHA class IV heart failure", "exclusion", parse_note(hf), hf)
    assert r.verdict == "unknown"  # base condition present, qualifier not documented -> human review


def test_unknown_exclusion_blocks_recommendation():
    results = [CriterionResult(criterion="Asthma", kind="inclusion", verdict="met", evidence=""),
               CriterionResult(criterion="Severe exacerbation within 4 weeks", kind="exclusion", verdict="unknown", evidence="")]
    assert decide(results)[0] == "needs_review"


# -- real corpus end-to-end -------------------------------------------------------------------------
def test_corpus_snapshot_shape():
    trials, meta = load_ctgov(), ctgov_meta()
    assert len(trials) == meta["n_trials"] >= 400
    assert len(meta["conditions"]) >= 10
    assert all(t.source == "ctgov" and t.id.startswith("NCT") for t in trials)


def test_ctgov_match_applies_hard_filters(ctgov_matcher):
    patient, matches = ctgov_matcher.match("13-year-old boy with moderate persistent asthma on inhaled budesonide, "
                                           "two exacerbations last year.", k=10)
    assert patient.age == 13
    for m in matches:
        trial = ctgov_matcher.get(m.trial_id)
        if not (trial.min_age <= 13 <= trial.max_age):
            assert m.status == "ineligible"
        assert m.url and m.source == "ctgov"


def test_ctgov_eval_runs_on_labelled_subset(ctgov_matcher):
    qrels = {pid: rows for pid, rows in load_qrels().items() if pid in {"E01", "E12", "E21"}}
    res = evaluate_ctgov(ctgov_matcher, qrels=qrels)
    assert res["patients"] == 3
    for m in ("bm25", "dense", "hybrid"):
        assert 0 < res["retrieval"][m]["ndcg@10"] <= 1
    assert res["eligibility"]["unjudged_recommendations"] == 0


def test_ndcg():
    assert ndcg_at_k(["a", "b"], {"a": 2, "b": 1}) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}) < 1.0


# -- API ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_api_search_and_listing(client):
    r = client.get("/trials/search", params={"condition": "asthma", "limit": 5})
    assert r.status_code == 200 and 0 < len(r.json()) <= 5
    assert all(x["id"].startswith("NCT") and x["url"] for x in r.json())
    assert client.get("/trials/search", params={"condition": "asthma", "corpus": "teaching"}).json()[0]["id"] == "NCT-AST-006"
    assert client.get("/trials/search").status_code == 422
    page = client.get("/trials", params={"limit": 7, "offset": 3}).json()
    assert len(page) == 7
    nct = page[0]["id"]
    assert client.get(f"/trials/{nct}").json()["source"] == "ctgov"
    health = client.get("/health").json()
    assert health["corpora"]["ctgov"] >= 400 and health["ctgov_snapshot"]


def test_api_match_defaults_to_real_corpus(client):
    r = client.post("/match", json={"note": T2D, "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["corpus"] == "ctgov"
    assert body["matches"] and all(m["trial_id"].startswith("NCT0") for m in body["matches"])
    assert client.post("/match", json={"note": T2D, "corpus": "nope"}).status_code == 422
