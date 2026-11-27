"""Heuristic clinical-note parser and criterion checker (offline fallback + guard rails for the LLM)."""
from __future__ import annotations

import re

from .models import CriterionResult, PatientProfile

LAB_PATTERNS = {
    "hba1c": r"(?:hba1c|a1c)[^0-9]{0,12}(\d+(?:\.\d+)?)",
    "egfr": r"egfr[^0-9]{0,12}(\d+(?:\.\d+)?)",
    "bmi": r"bmi[^0-9]{0,12}(\d+(?:\.\d+)?)",
    "ef": r"(?:ejection fraction|lvef|\bef\b)[^0-9]{0,12}(\d+(?:\.\d+)?)",
    "phq9": r"phq-?9[^0-9]{0,12}(\d+(?:\.\d+)?)",
    "mmse": r"mmse[^0-9]{0,12}(\d+(?:\.\d+)?)",
    "eosinophils": r"eosinophils?[^0-9]{0,12}(\d+(?:\.\d+)?)",
    "uacr": r"(?:uacr|albumin-to-creatinine)[^0-9]{0,12}(\d+(?:\.\d+)?)",
}

CONDITION_TERMS = [
    "type 2 diabetes", "type 1 diabetes", "breast cancer", "prostate cancer", "alzheimer", "mild cognitive impairment",
    "asthma", "copd", "heart failure", "depression", "major depressive disorder", "bipolar", "psychosis", "obesity",
    "rheumatoid arthritis", "chronic kidney disease", "pancreatitis", "medullary thyroid carcinoma", "dialysis",
    "kidney transplant", "tuberculosis", "venous thromboembolism", "brain metastases", "pregnan", "smoker",
    "suicidal ideation", "stroke", "hormone receptor positive", "her2 negative", "her2-low", "metastatic",
    "albuminuria", "interstitial lung disease", "seizures", "substance use disorder",
]
NEGATION = re.compile(r"\b(?:no|denies|without|negative for|never|not)\b(?:\s+(?:history of|known|prior|a))*\s+([a-z0-9 \-]+?)(?:[.,;]|$| or | and )")
MED_TERMS = ["androgen receptor pathway inhibitor", "metformin", "insulin", "ace inhibitor", "arb", "lisinopril", "losartan", "methotrexate", "warfarin",
             "apixaban", "anticoagulant", "inhaled corticosteroid", "sertraline", "aromatase inhibitor", "enzalutamide"]


# Drug -> class expansion so "apixaban" satisfies an "anticoagulant use" exclusion.
MED_CLASSES = {
    "apixaban": "anticoagulant", "rivaroxaban": "anticoagulant", "warfarin": "anticoagulant",
    "lisinopril": "ace inhibitor", "enalapril": "ace inhibitor", "losartan": "arb",
    "enzalutamide": "androgen receptor pathway inhibitor", "letrozole": "aromatase inhibitor",
}


def parse_note(note: str) -> PatientProfile:
    text = note.lower()
    age = re.search(r"(\d{1,3})\s*(?:-|\s)?(?:year|yo|y/o|yr)", text)
    sex = "female" if re.search(r"\b(female|woman|she)\b", text) else "male" if re.search(r"\b(male|man|he)\b", text) else "unknown"
    negated = [m.group(1).strip() for m in NEGATION.finditer(text)]
    neg_text = " ".join(negated)
    found = [c for c in CONDITION_TERMS if c in text and c not in neg_text]
    labs = {k: float(m.group(1)) for k, p in LAB_PATTERNS.items() if (m := re.search(p, text))}
    return PatientProfile(
        age=int(age.group(1)) if age else None,
        sex=sex,
        conditions=found,
        history=[c for c in found if f"history of {c}" in text],
        medications=sorted({m for m in MED_TERMS if m in text} | {c for d, c in MED_CLASSES.items() if d in text}),
        labs=labs,
        negated=negated,
    )


_NUM = r"(\d+(?:\.\d+)?)"
_LAB_ALIASES = {"hba1c": "hba1c", "egfr": "egfr", "bmi": "bmi", "ejection fraction": "ef", "phq-9": "phq9",
                "mmse": "mmse", "eosinophils": "eosinophils", "albumin-to-creatinine": "uacr"}


def _numeric_check(criterion: str, labs: dict[str, float]) -> tuple[bool, str] | None:
    c = criterion.lower()
    lab = next((v for k, v in _LAB_ALIASES.items() if k in c), None)
    if lab is None:
        return None
    if lab not in labs:
        return None
    val = labs[lab]
    if m := re.search(rf"between {_NUM}%? and {_NUM}", c):
        lo, hi = float(m.group(1)), float(m.group(2))
        return lo <= val <= hi, f"{lab}={val} vs [{lo}, {hi}]"
    if m := re.search(rf"(?:below|under|less than) {_NUM}", c):
        return val < float(m.group(1)), f"{lab}={val} vs <{m.group(1)}"
    if m := re.search(rf"(?:above|over|greater than) {_NUM}", c):
        return val > float(m.group(1)), f"{lab}={val} vs >{m.group(1)}"
    if m := re.search(rf"{_NUM}%? or (?:greater|more)", c):
        return val >= float(m.group(1)), f"{lab}={val} vs >={m.group(1)}"
    if m := re.search(rf"{_NUM}%? or less", c):
        return val <= float(m.group(1)), f"{lab}={val} vs <={m.group(1)}"
    return None


def heuristic_assess(criterion: str, kind: str, patient: PatientProfile, note: str) -> CriterionResult:
    numeric = _numeric_check(criterion, patient.labs)
    if numeric is not None:
        ok, ev = numeric
        return CriterionResult(criterion=criterion, kind=kind, verdict="met" if ok else "not_met", evidence=ev)
    c = criterion.lower()
    note_l = note.lower()
    facts = patient.conditions + patient.history + patient.medications
    for term in CONDITION_TERMS + MED_TERMS:
        if term in c:
            if any(term in n for n in patient.negated):
                return CriterionResult(criterion=criterion, kind=kind, verdict="not_met", evidence=f"note negates '{term}'")
            if any(term in f for f in facts):
                return CriterionResult(criterion=criterion, kind=kind, verdict="met", evidence=f"note mentions '{term}'")
    # Exclusions that are never mentioned are assumed absent; inclusions stay unknown for human review.
    if kind == "exclusion":
        return CriterionResult(criterion=criterion, kind=kind, verdict="not_met", evidence="not mentioned in note")
    words = [w for w in re.findall(r"[a-z]{5,}", c)]
    if words and sum(w in note_l for w in words) / len(words) >= 0.5:
        return CriterionResult(criterion=criterion, kind=kind, verdict="met", evidence="keyword overlap with note")
    return CriterionResult(criterion=criterion, kind=kind, verdict="unknown", evidence="insufficient information")
