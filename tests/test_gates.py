"""Requirement gates: hard requirements the note must confirm before a trial can be recommended."""
import pytest

from trialmatch.gates import apply_gate, requirement_checks, title_gate
from trialmatch.matcher import decide
from trialmatch.models import CriterionResult
from trialmatch.parsing import heuristic_assess, parse_note


def verdicts(criterion: str, note: str) -> list[str]:
    return [v for v, _ in requirement_checks(criterion, note, parse_note(note))]


def gated(criterion: str, note: str, verdict: str = "met") -> CriterionResult:
    r = CriterionResult(criterion=criterion, kind="inclusion", verdict=verdict, evidence="base matched")
    return apply_gate(r, note, parse_note(note))


EARLY_BC = "66-year-old woman with early-stage HR+ HER2-negative breast cancer after mastectomy, on adjuvant tamoxifen."
MET_BC = "54-year-old woman with HR+ HER2-negative metastatic breast cancer with bone and liver metastases. No brain metastases."
EGFR_NSCLC = "64-year-old woman with metastatic NSCLC (adenocarcinoma) harboring an EGFR exon 19 deletion, progressed on osimertinib."
SQ_NSCLC = "70-year-old man with stage IV squamous non-small cell lung cancer, PD-L1 TPS 60%, treatment-naive. ECOG 1."
STAGE3 = "59-year-old woman with stage III unresectable NSCLC after concurrent chemoradiation. No EGFR mutation and no ALK rearrangement."


@pytest.mark.parametrize("criterion,note,expected", [
    ("Histologically confirmed advanced breast cancer", EARLY_BC, "contradict"),
    ("Histologically confirmed advanced breast cancer", MET_BC, "confirm"),
    ("Metastatic (stage IV) non-squamous NSCLC", STAGE3, "contradict"),  # stage III is not metastatic
    ("Locally advanced/metastatic unresectable NSCLC", STAGE3, "confirm"),  # either setting is acceptable
    ("Resectable non-small cell lung cancer, as determined by a thoracic surgeon", SQ_NSCLC, "contradict"),
    ("Breast cancer, stage", "A woman with breast cancer.", None),
])
def test_disease_setting(criterion, note, expected):
    got = verdicts(criterion, note)
    assert (got[0] if got else None) == expected


@pytest.mark.parametrize("criterion,note,expected", [
    ("Newly diagnosed type 2 diabetes", "61-year-old man with type 2 diabetes for 12 years on metformin.", "contradict"),
    ("Time since the initial diagnosis of T2D must not exceed 3 months", "Type 2 diabetes diagnosed 2 years ago.", "contradict"),
    ("Time since the initial diagnosis of T2D must not exceed 3 months", "Type 2 diabetes diagnosed 6 weeks ago.", "confirm"),
    ("Newly diagnosed type 2 diabetes", "Woman with type 2 diabetes on metformin.", "unknown"),
])
def test_recent_diagnosis(criterion, note, expected):
    assert verdicts(criterion, note) == [expected]


@pytest.mark.parametrize("criterion,note,expected", [
    ("Stage IIIB or IV NSCLC with EGFR mutations", EGFR_NSCLC, ["confirm", "confirm"]),
    ("Stage IIIB or IV NSCLC with EGFR mutations", SQ_NSCLC, ["confirm", "unknown"]),  # EGFR status never tested
    ("Stage IIIB or IV NSCLC with EGFR mutations", STAGE3, ["confirm", "contradict"]),
    ("No EGFR sensitive mutations or ALK gene translocations.", STAGE3, ["confirm", "confirm"]),
    ("No EGFR sensitive mutations or ALK gene translocations.", EGFR_NSCLC, ["contradict", "unknown"]),
    ("ALK positive", EGFR_NSCLC, ["unknown"]),
    ("BRCA mutant metastatic castration-resistant prostate cancer",
     "72-year-old man with mCRPC. Germline BRCA testing pending.", ["confirm", "unknown"]),
    ("Non-squamous NSCLC", SQ_NSCLC, ["contradict"]),
    ("Non-squamous NSCLC", EGFR_NSCLC, ["confirm"]),
    ("PD-L1 TPS >= 50%", SQ_NSCLC, ["confirm"]),
])
def test_biomarkers_and_histology(criterion, note, expected):
    assert verdicts(criterion, note) == expected


def test_egfr_gene_word_is_not_kidney_function():
    assert verdicts("eGFR >= 30 mL/min/1.73m2", "Woman with CKD, eGFR 45.") == []


@pytest.mark.parametrize("criterion,note,expected", [
    ("Inadequate response to, loss of response to, or intolerance to available RA therapies.",
     "38-year-old woman with early RA diagnosed 4 months ago, DMARD-naive, DAS28 4.8.", "contradict"),
    ("Inadequate response to, loss of response to, or intolerance to available RA therapies.",
     "51-year-old woman with RA, inadequate response to methotrexate and adalimumab.", "confirm"),
    ("Treatment naive", SQ_NSCLC, "confirm"),
    ("Treatment naive", EGFR_NSCLC, "contradict"),
    ("Progressed on at least one prior line of therapy", "Man with NSCLC, newly diagnosed.", "unknown"),
])
def test_treatment_history(criterion, note, expected):
    assert verdicts(criterion, note) == [expected]


@pytest.mark.parametrize("criterion,note,expected", [
    ("Current hospitalization with suspicion of an acute exacerbation of COPD (AECOPD)",
     "72-year-old woman with COPD, hospitalized for an exacerbation last month.", ["unknown"]),
    ("Diagnosed with chronic stable heart failure NYHA Class 3 or 4",
     "55-year-old man admitted with acute decompensated heart failure, LVEF 25%.", ["contradict", "unknown"]),
    ("NYHA Class II, III, or IVa heart failure symptoms", "Man with HFrEF, LVEF 30%, NYHA class II.", ["confirm"]),
    ("NYHA Class III-IV", "Man with HFrEF, NYHA class II.", ["contradict"]),
    ("Chronic hemodialysis, peritoneal dialysis or CKD 5 treated conservatively",
     "58-year-old man with chronic kidney disease stage 4, eGFR 22. Not yet on dialysis.", ["contradict"]),
    ("Chronic kidney disease stage 3 or 4", "Woman with CKD stage 4.", ["confirm"]),
    ("Clinical remission or low disease activity according to DAS28.", "Woman with RA, DAS28-CRP 5.4.", ["contradict"]),
    ("Adult participants with moderately to severely active RA.", "Woman with RA, DAS28 4.8.", ["confirm"]),
    ("The clinical dementia rating (CDR) was 0.5.", "Woman with MCI, MMSE 25.", ["unknown"]),
    ("Cerebrospinal fluid cytology confirms leptomeningeal metastases", MET_BC, ["unknown"]),
    ("Patient scheduled to initiate anti-PD-(L)1 therapy", EGFR_NSCLC, ["unknown"]),
    ("Participant is, in the opinion of the investigator, a suitable candidate for treatment", EGFR_NSCLC, []),
])
def test_acuity_stage_activity_site_plan(criterion, note, expected):
    assert verdicts(criterion, note) == expected


def test_gate_only_downgrades():
    assert gated("Advanced breast cancer", EARLY_BC).verdict == "not_met"
    unknown = gated("ALK positive", EGFR_NSCLC)
    assert unknown.verdict == "unknown" and unknown.critical
    assert gated("Advanced breast cancer", EARLY_BC, verdict="not_met").verdict == "not_met"
    assert gated("Advanced breast cancer", MET_BC).verdict == "met"
    # a `critical` flag supplied by the LLM is never trusted
    r = CriterionResult(criterion="Age >= 18", kind="inclusion", verdict="met", evidence="", critical=True)
    assert apply_gate(r, MET_BC, parse_note(MET_BC)).critical is False
    exc = CriterionResult(criterion="Advanced disease", kind="exclusion", verdict="met", evidence="")
    assert apply_gate(exc, EARLY_BC, parse_note(EARLY_BC)) == exc  # exclusions are not gated


def test_title_gate():
    t = title_gate("A Retrospective Study of EGFR-TKIs, Gefitinib, Erlotinib and Osimertinib in NSCLC", SQ_NSCLC,
                   parse_note(SQ_NSCLC))
    assert t is not None and t.verdict == "unknown" and t.critical
    assert title_gate("EGFR-TKIs in NSCLC", STAGE3, parse_note(STAGE3)).verdict == "not_met"
    assert title_gate("Semaglutide in Adults With Obesity", "Woman with obesity, BMI 38.", parse_note("x")) is None
    assert title_gate("Early Rheumatoid Arthritis Lung Disease Study", "Woman with RA.", parse_note("Woman with RA.")) is None


def test_decide_never_recommends_past_a_critical_unknown():
    results = [CriterionResult(criterion="Age >= 18", kind="inclusion", verdict="met", evidence=""),
               CriterionResult(criterion="Breast cancer", kind="inclusion", verdict="met", evidence=""),
               CriterionResult(criterion="ALK positive", kind="inclusion", verdict="unknown", evidence="", critical=True)]
    status, coverage, reasons = decide(results)
    assert status == "needs_review" and coverage > 0.5 and any("confirm requirement" in r for r in reasons)
    results[-1] = results[-1].model_copy(update={"critical": False})
    assert decide(results)[0] == "likely_eligible"


def test_lactation_and_post_negation():
    note = "44-year-old woman with major depressive disorder, MADRS 26. Four months postpartum and breastfeeding."
    p = parse_note(note)
    assert heuristic_assess("Pregnancy or lactation", "exclusion", p, note).verdict == "met"
    dem = "79-year-old man with Alzheimer's dementia, MMSE 18."
    assert heuristic_assess("According to DSM-IV, the diagnostic standard of dementia was not met.", "inclusion",
                            parse_note(dem), dem).verdict == "not_met"


def test_heldout_set_is_fully_labelled_and_unsafe_rate_does_not_regress():
    from trialmatch.evaluate import EVAL_DIR, evaluate_ctgov, load_qrels
    from trialmatch.matcher import TrialMatcher

    r = evaluate_ctgov(TrialMatcher(corpus="ctgov"), load_qrels(EVAL_DIR / "heldout_qrels_full.jsonl"),
                       patients_path=EVAL_DIR / "heldout_patients.json")["eligibility"]
    assert r["unjudged_recommendations"] == 0
    assert r["unsafe_rate"] <= 0.16  # 0.15 when frozen; see README "held-out"
