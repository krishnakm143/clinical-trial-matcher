"""ClinicalTrials.gov client + eligibility parser, run offline against recorded real API responses."""
import io
import json
import urllib.error

import pytest

from trialmatch.ctgov import (
    CTGovClient,
    ReplayMiss,
    ingest,
    load_corpus,
    parse_age,
    parse_sex,
    redact,
    save_corpus,
    split_eligibility,
    study_to_trial,
)


@pytest.fixture(scope="module")
def samples(fixtures):
    """Real `eligibilityCriteria` blocks recorded from ClinicalTrials.gov, chosen for their ugly formatting."""
    return json.loads((fixtures / "eligibility_samples.json").read_text())


@pytest.fixture()
def replay(fixtures):
    return CTGovClient(mode="replay", fixtures_dir=fixtures / "ctgov")


# -- age / sex ------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,default,expected", [
    ("18 Years", 0, 18), ("65 Years", 120, 65), ("6 Months", 0, 0), ("18 Months", 0, 1), ("12 Weeks", 0, 0),
    ("N/A", 0, 0), (None, 120, 120), ("", 120, 120), ("17.5 Years", 0, 17), ("garbage", 7, 7),
])
def test_parse_age(raw, default, expected):
    assert parse_age(raw, default) == expected


def test_parse_sex():
    assert (parse_sex("FEMALE"), parse_sex("MALE"), parse_sex("ALL"), parse_sex(None)) == ("female", "male", "all", "all")


# -- eligibility splitting on real, messy text ----------------------------------------------------
def test_standard_headers_and_bullets():
    inc, exc = split_eligibility("Inclusion Criteria:\n\n* Adults with T2D\n* HbA1c \\> 7%\n\nExclusion Criteria:\n\n* Pregnancy")
    assert inc == ["Adults with T2D", "HbA1c > 7%"]  # markdown escapes are undone
    assert exc == ["Pregnancy"]


@pytest.mark.parametrize("header", ["Key Inclusion Criteria:", "INCLUSION CRITERIA", "Inclusion criteria -", "* INCLUSION CRITERIA:",
                                    "Participants are eligible to be included in the study only if all of the following criteria apply:"])
def test_header_variants(header):
    inc, exc = split_eligibility(f"{header}\n1. Age 18 or older\n2. Asthma\n\nKey Exclusion Criteria:\n1. Smoker")
    assert inc == ["Age 18 or older", "Asthma"] and exc == ["Smoker"]


def test_inline_numbered_paragraph(samples):
    inc, exc = split_eligibility(samples["NCT07238894"])  # "* 1\\) Aged 18 or above; 2) Breast cancer ...; 3) ..."
    assert inc[:2] == ["Aged 18 or above", "Breast cancer confirmed by core needle biopsy"]
    assert len(inc) == 6 and len(exc) == 4


def test_escaped_first_number_then_inline(samples):
    inc, _ = split_eligibility(samples["NCT06830083"])  # "1\\. Pathological diagnosis ... 2. Complete ... 3. ..."
    assert len(inc) == 4 and inc[1].startswith("Complete breast cancer resection")


def test_exclusion_header_inside_numbered_list(samples):
    inc, exc = split_eligibility(samples["NCT06065930"])  # "9. Consent ...\n\n   Exclusion Criteria:\n10. ..."
    assert inc[-1] == "Consent given to participate"
    assert exc[0].startswith("First-degree relative with known T2D")


def test_roman_numeral_runs(samples):
    inc, exc = split_eligibility(samples["NCT06814171"])  # "i) physician-diagnosed T2D, ii) 30-79 years old and iii) ..."
    assert inc == ["physician-diagnosed T2D", "30-79 years old", "on stable medication for at least 3 months"]
    assert exc[0] == "Use of exogenous insulin"


def test_comma_run_on_and_withdrawal_section(samples):
    inc, exc = split_eligibility(samples["NCT07731477"])
    assert "Female and aged 18 years or older" in inc
    assert "History of seizures" in exc
    assert not any(c.startswith("They discontinue") for c in exc)  # withdrawal criteria are not exclusions


def test_fullwidth_colon_midline_header(samples):
    inc, exc = split_eligibility(samples["NCT07329231"])  # "... 70 years. Exclusion Criteria： acute complications ..."
    assert len(inc) == 1 and "Exclusion" not in inc[0]
    assert exc[0].startswith("acute complications of diabetes")


def test_header_with_inline_content(samples):
    inc, exc = split_eligibility(samples["NCT07542834"])  # "Inclusion Criteria: able to read ..." then "\\-"
    assert inc[0].startswith("able to read and speak English") and exc[0].startswith("unable to read")


def test_nested_lists_keep_context(samples):
    inc, exc = split_eligibility(samples["NCT07205822"])
    organ = next(c for c in inc if c.startswith("Adequate bone marrow"))
    assert "Haemoglobin ≥ 9.0 g/dL" in organ  # sub-items are folded into their parent criterion
    assert any(c.startswith("Uncontrolled or significant cardiac disease including: Congestive heart failure") for c in exc)
    assert "Fatigue" not in exc  # "toxicities that may be enrolled" stay attached to their exception lead-in


def test_no_exclusion_header_and_section_banners(samples):
    inc, exc = split_eligibility(samples["NCT06500481"])
    assert exc == [] and "Age ≥ 18" in inc
    assert any(c.startswith("Patients must have newly diagnosed leptomeningeal metastasis") and " OR " in c for c in inc)


def test_cohort_label_is_not_a_criterion(samples):
    _, exc = split_eligibility(samples["NCT06325488"])  # "Control group Inclusion criteria" / "... consent Exclusion criteria"
    assert "Control group" not in exc and "A genetically-verified diagnosis of Fabry disease." in exc


def test_every_sample_splits(samples):
    for nct, text in samples.items():
        inc, exc = split_eligibility(text)
        assert inc, nct
        assert all(len(c) >= 3 for c in inc + exc), nct


def test_redact_contact_details():
    mailbox, phone = "study.team" + "@" + "example.org", "-".join(["555", "123", "4567"])  # built at runtime: no contact data in files
    assert redact(f"email {mailbox} or call {phone}") == "email [email removed] or call [phone removed]"
    assert redact("HbA1c 7.0-10.5% and age 18-75") == "HbA1c 7.0-10.5% and age 18-75"


# -- client: replay, paging, retries, caching ------------------------------------------------------
def test_replay_paging_and_parsing(replay):
    trials = replay.search("asthma", page_size=3, max_studies=5)
    assert len(trials) == 5 and len({t.id for t in trials}) == 5
    assert replay.requests_made == 0  # served entirely from tests/fixtures
    t = trials[0]
    assert t.id.startswith("NCT") and t.source == "ctgov" and t.status == "RECRUITING"
    assert t.condition == "asthma" and t.query_conditions == ["asthma"]
    assert t.inclusion and 0 <= t.min_age <= t.max_age <= 120


def test_replay_single_study(replay):
    t = replay.get_study("NCT07238894")
    assert t.id == "NCT07238894" and t.sex == "female" and len(t.inclusion) == 6


def test_replay_miss_is_loud(replay):
    with pytest.raises(ReplayMiss):
        replay.search("a condition that was never recorded")


def test_ingest_from_fixtures_dedupes_and_records_meta(replay, tmp_path):
    trials, meta = ingest(replay, ["asthma", "copd"], per_condition=5, page_size=3)
    assert meta["conditions"] == {"asthma": 5, "copd": 5 - (10 - len(trials))}
    assert meta["api_version"] and meta["n_trials"] == len(trials)
    path = save_corpus(trials, tmp_path / "c.jsonl.gz", meta)
    loaded, meta2 = load_corpus(path)
    assert [t.id for t in loaded] == [t.id for t in trials] and meta2 == meta


def test_retries_then_caches(monkeypatch, tmp_path):
    calls = {"n": 0}
    body = json.dumps({"studies": [], "nextPageToken": None}).encode()

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {"Retry-After": "0"}, None)
        return Resp(body)

    monkeypatch.setattr("trialmatch.ctgov.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("trialmatch.ctgov.time.sleep", lambda s: None)
    client = CTGovClient(cache_dir=tmp_path, backoff=0, min_interval=0)
    assert client.get("studies", {"query.cond": "x"}) == {"studies": [], "nextPageToken": None}
    assert calls["n"] == 3
    client.get("studies", {"query.cond": "x"})  # second call is a cache hit
    assert calls["n"] == 3


def test_non_retryable_error_raises(monkeypatch):
    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "bad request", {}, None)

    monkeypatch.setattr("trialmatch.ctgov.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(urllib.error.HTTPError):
        CTGovClient(min_interval=0).get("studies", {"query.cond": "x"})


def test_study_without_criteria_is_skipped():
    assert study_to_trial({"protocolSection": {"identificationModule": {"nctId": "NCT0"}, "eligibilityModule": {}}}) is None
