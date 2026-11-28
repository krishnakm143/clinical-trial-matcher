"""Heuristic clinical-note parser and criterion checker (offline fallback + guard rails for the LLM).

Three layers, each conservative:

1. A small clinical lexicon (`CONCEPTS`) maps surface forms to canonical concepts ("T2DM", "type II
   diabetes" -> type 2 diabetes; "apixaban" -> anticoagulant). It is applied to notes *and* to criteria.
2. A numeric engine reads thresholds from real registry text: `HbA1c 7.0-10.5%`, `eGFR >= 30 mL/min/1.73m2`,
   `BMI ≥ 27 kg/m2`, `ECOG 0, 1 or 2`, `at least 18 years of age`, `no more than 10.5%`, `\\<` escapes, etc.
3. A polarity-aware matcher: "No prior systemic therapy" is satisfied when the note *negates* the concept,
   and mentions after "other than / except" are ignored ("other malignancy except breast cancer").

Anything it cannot decide is `unknown` (inclusion) so a human reviews it; nothing is silently eligible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import CriterionResult, PatientProfile

# ---------------------------------------------------------------------------------------------------
# Lexicon
# ---------------------------------------------------------------------------------------------------
# canonical -> (kind, regex). Regexes run on lower-cased text unless they start with (?-i:...).
CONCEPTS: dict[str, tuple[str, str]] = {
    # diseases / phenotypes
    "type 2 diabetes": ("condition", r"type (?:2|ii) diabetes|\bt2dm?\b|type 2 dm\b|non-insulin[- ]dependent diabetes|\bniddm\b"),
    "type 1 diabetes": ("condition", r"type (?:1|i) diabetes|\bt1dm?\b|type 1 dm\b|insulin[- ]dependent diabetes|\biddm\b"),
    "prediabetes": ("condition", r"pre-?diabet|impaired (?:fasting glucose|glucose tolerance)"),
    "obesity": ("condition", r"\bobes(?:e|ity)\b"),
    "chronic kidney disease": ("condition", r"chronic kidney disease|\bckd\b|chronic renal (?:failure|insufficiency)|diabetic kidney disease|diabetic nephropathy"),
    "dialysis": ("condition", r"dialysis"),
    "kidney transplant": ("condition", r"(?:kidney|renal) transplant"),
    "heart failure": ("condition", r"heart failure|\bhfr?ef\b|\bhfpef\b|\bhfmref\b|\bchf\b|cardiac failure"),
    "hfref": ("condition", r"\bhfref\b|heart failure with reduced ejection fraction|reduced ejection fraction"),
    "hfpef": ("condition", r"\bhfpef\b|heart failure with preserved ejection fraction|preserved ejection fraction"),
    "atrial fibrillation": ("condition", r"atrial fibrillation|\bafib\b|(?-i:\bAF\b)"),
    "hypertension": ("condition", r"\bhypertension\b|high blood pressure"),
    "myocardial infarction": ("condition", r"myocardial infarction|heart attack|(?-i:\bMI\b)"),
    "stroke": ("condition", r"\bstroke\b|cerebrovascular accident|(?-i:\bCVA\b)"),
    "venous thromboembolism": ("condition", r"venous thromboembolism|\bvte\b|deep vein thrombosis|\bdvt\b|pulmonary embol"),
    "breast cancer": ("condition", r"breast cancer|breast carcinoma|carcinoma of the breast|\btnbc\b"),
    "prostate cancer": ("condition", r"prostate cancer|prostate adenocarcinoma|adenocarcinoma of the prostate|prostatic (?:adeno)?carcinoma|\bm?crpc\b|\bm[hc]spc\b"),
    "non-small cell lung cancer": ("condition", r"non[- ]?small[- ]cell lung (?:cancer|carcinoma)|\bnsclc\b"),
    "small cell lung cancer": ("condition", r"(?<!non-)(?<!non )\bsmall[- ]cell lung (?:cancer|carcinoma)|\bsclc\b"),
    "colorectal cancer": ("condition", r"colorectal cancer|colon cancer|rectal cancer"),
    "medullary thyroid carcinoma": ("condition", r"medullary thyroid|\bmtc\b|multiple endocrine neoplasia|\bmen ?2\b"),
    "brain metastases": ("condition", r"brain metastas[ie]s|cns metastas[ie]s|brain mets|intracranial metastas"),
    "metastatic": ("condition", r"\bmetasta(?:tic|sis|ses)\b|stage iv\b"),
    "hormone receptor positive": ("condition", r"hormone receptor[- ]positive|\bhr\+|\bhr-positive|\ber\+|\ber-positive|estrogen receptor[- ]positive"),
    "triple negative": ("condition", r"triple[- ]negative|\btnbc\b"),
    "her2 negative": ("condition", r"her2[- ]negative|her2-(?![a-z0-9])|her2 neg\b|her2-low|her2 low"),
    "her2-low": ("condition", r"her2[- ]low"),
    "her2 positive": ("condition", r"her2[- ]positive|her2\+|her2-amplified|her2 amplif"),
    "egfr mutation": ("condition", r"(?-i:\bEGFR\b)[- ](?:mutat|mutant|exon|sensitizing)|egfr-mutated|egfr\+"),
    "alk positive": ("condition", r"\balk\b[- ](?:positive|rearrang|fusion)|alk\+"),
    "castration-resistant": ("condition", r"castrat\w*[- ]resistant|\bm?crpc\b"),
    "hormone-sensitive": ("condition", r"(?:hormone|castration)[- ]sensitive|\bm[hc]spc\b"),
    "alzheimer": ("condition", r"alzheimer"),
    "mild cognitive impairment": ("condition", r"mild cognitive impairment|(?-i:\bMCI\b)"),
    "dementia": ("condition", r"\bdementia\b"),
    "amyloid positive": ("condition", r"amyloid[- ]positive|positive amyloid|amyloid pet (?:scan )?(?:was )?positive|elevated amyloid"),
    "asthma": ("condition", r"\basthma"),
    "copd": ("condition", r"\bcopd\b|chronic obstructive pulmonary disease|\bemphysema\b"),
    "interstitial lung disease": ("condition", r"interstitial lung disease|(?-i:\bILD\b)|pneumonitis"),
    "major depressive disorder": ("condition", r"major depressive disorder|major depression|(?-i:\bMDD\b)"),
    "depression": ("condition", r"\bdepress(?:ion|ive)\b"),
    "bipolar": ("condition", r"bipolar"),
    "psychosis": ("condition", r"psychos[ie]s|psychotic|schizophreni"),
    "suicidal ideation": ("condition", r"suicid"),
    "seizures": ("condition", r"seizure|epilep"),
    "substance use disorder": ("condition", r"substance (?:use|abuse)|alcohol (?:use disorder|abuse|dependence)|drug abuse"),
    "rheumatoid arthritis": ("condition", r"rheumatoid arthritis|(?-i:\bRA\b)"),
    "pancreatitis": ("condition", r"pancreatitis"),
    "tuberculosis": ("condition", r"tuberculosis|(?-i:\bTB\b)"),
    "hepatitis b": ("condition", r"hepatitis b|(?-i:\bHBV\b)"),
    "hepatitis c": ("condition", r"hepatitis c|(?-i:\bHCV\b)"),
    "hiv": ("condition", r"(?-i:\bHIV\b)|human immunodeficiency virus"),
    "pregnancy": ("condition", r"pregnan"),
    "breastfeeding": ("condition", r"breast-?feeding|\blactat(?:ing|ion)\b|nursing (?:mother|women|an infant)|postpartum and nursing"),
    "smoker": ("condition", r"\bsmok(?:er|es|ing)\b|cigarette"),
    "albuminuria": ("condition", r"albuminuria|proteinuria"),
    "diabetic ketoacidosis": ("condition", r"ketoacidosis|(?-i:\bDKA\b)"),
    # medications / therapy classes
    "metformin": ("med", r"metformin"),
    "insulin": ("med", r"\binsulin\b(?! resistance| sensitivity| secretion| level)|insulin glargine|insulin degludec"),
    "sglt2 inhibitor": ("med", r"sglt-?2|empagliflozin|dapagliflozin|canagliflozin|ertugliflozin|sotagliflozin"),
    "glp-1 receptor agonist": ("med", r"glp-?1|semaglutide|liraglutide|dulaglutide|exenatide|tirzepatide"),
    "dpp-4 inhibitor": ("med", r"dpp-?4|sitagliptin|linagliptin|saxagliptin|alogliptin"),
    "sulfonylurea": ("med", r"sulfonylurea|glipizide|glimepiride|glyburide|gliclazide"),
    "anticoagulant": ("med", r"anticoagula|warfarin|apixaban|rivaroxaban|dabigatran|edoxaban|\bdoac\b"),
    "ace inhibitor": ("med", r"ace inhibitor|\bace-?i\b|lisinopril|enalapril|ramipril|perindopril|captopril"),
    "arb": ("med", r"angiotensin (?:ii )?receptor blocker|\barbs?\b|losartan|valsartan|irbesartan|candesartan|telmisartan|olmesartan"),
    "arni": ("med", r"sacubitril|entresto|\barni\b"),
    "beta blocker": ("med", r"beta[- ]blocker|metoprolol|bisoprolol|carvedilol"),
    "mineralocorticoid receptor antagonist": ("med", r"spironolactone|eplerenone|finerenone|mineralocorticoid receptor antagonist|\bmra\b"),
    "statin": ("med", r"\bstatins?\b|atorvastatin|rosuvastatin|simvastatin|pravastatin"),
    "methotrexate": ("med", r"methotrexate"),
    "biologic dmard": ("med", r"biologic dmard|\btnf\b|anti-tnf|tnf inhibitor|adalimumab|etanercept|infliximab|certolizumab|golimumab|tocilizumab|sarilumab|abatacept|rituximab"),
    "jak inhibitor": ("med", r"jak inhibitor|tofacitinib|baricitinib|upadacitinib|filgotinib"),
    "inhaled corticosteroid": ("med", r"inhaled corticosteroid|(?-i:\bICS\b)|fluticasone|budesonide|beclomethasone|mometasone"),
    "oral corticosteroid": ("med", r"oral (?:cortico)?steroid|systemic (?:cortico)?steroid|prednisone|prednisolone"),
    "asthma biologic": ("med", r"omalizumab|mepolizumab|benralizumab|dupilumab|tezepelumab|reslizumab"),
    "antidepressant": ("med", r"antidepressant|\bssri\b|\bsnri\b|sertraline|escitalopram|citalopram|fluoxetine|paroxetine|venlafaxine|duloxetine|bupropion|mirtazapine"),
    "aromatase inhibitor": ("med", r"aromatase inhibitor|letrozole|anastrozole|exemestane"),
    "cdk4/6 inhibitor": ("med", r"cdk ?4/6|palbociclib|ribociclib|abemaciclib"),
    "androgen receptor pathway inhibitor": ("med", r"androgen receptor (?:pathway )?inhibitor|\barpi\b|enzalutamide|abiraterone|apalutamide|darolutamide"),
    "androgen deprivation therapy": ("med", r"androgen deprivation|(?-i:\bADT\b)|leuprolide|goserelin|degarelix|relugolix"),
    "chemotherapy": ("med", r"chemotherap|chemoradi|chemo-radi|docetaxel|paclitaxel|carboplatin|cisplatin|pemetrexed|capecitabine"),
    "immunotherapy": ("med", r"immunotherap|checkpoint inhibitor|pembrolizumab|nivolumab|atezolizumab|durvalumab|anti-pd-?l?1"),
    "egfr tki": ("med", r"osimertinib|erlotinib|gefitinib|afatinib|egfr tki"),
    "cholinesterase inhibitor": ("med", r"donepezil|rivastigmine|galantamine|cholinesterase inhibitor"),
    "anti-amyloid antibody": ("med", r"lecanemab|donanemab|aducanumab|anti-amyloid"),
    "antidiabetic medication": ("med", r"antihyperglyc\w*|anti-?diabet\w* (?:drug|medication|agent|therap)|glucose[- ]lowering|"
                                       r"(?:oral )?hypoglyc[a]?emic (?:agent|drug|medication)s?"),
}
_COMPILED = {k: re.compile(p, re.I) for k, (_, p) in CONCEPTS.items()}
# Patterns used on *criteria* where the note pattern is too broad ("leptomeningeal metastases" is not "metastatic disease").
_CRITERION_PATTERNS = {"metastatic": re.compile(r"\bmetastatic\b(?!\s+to\b)|\bstage iv\b|\bdistant metastas[ie]s\b", re.I)}
# A concept implies its parents (HFrEF is heart failure; MCI due to AD is not Alzheimer, so no link there).
_GLUCOSE_LOWERING = ["metformin", "insulin", "sglt2 inhibitor", "glp-1 receptor agonist", "dpp-4 inhibitor", "sulfonylurea"]
IMPLIES = {**{m: ["antidiabetic medication"] for m in _GLUCOSE_LOWERING}, "hfref": ["heart failure"], "hfpef": ["heart failure"], "her2-low": ["her2 negative"],
           "triple negative": ["her2 negative", "breast cancer"], "castration-resistant": ["prostate cancer"],
           "hormone-sensitive": ["prostate cancer"], "major depressive disorder": ["depression"]}
# Mutually exclusive phenotypes: having one makes the other false.
MUTEX = [("type 1 diabetes", "type 2 diabetes"), ("her2 positive", "her2 negative"), ("hormone receptor positive", "triple negative"),
         ("castration-resistant", "hormone-sensitive"), ("hfref", "hfpef"), ("non-small cell lung cancer", "small cell lung cancer")]

# Back-compat names used elsewhere / by the LLM prompt.
CONDITION_TERMS = [k for k, (kind, _) in CONCEPTS.items() if kind == "condition"]
MED_TERMS = [k for k, (kind, _) in CONCEPTS.items() if kind == "med"]
# Primary diagnoses used to decide whether a trial is on-topic for a patient.
PRIMARY = {"type 2 diabetes", "type 1 diabetes", "prediabetes", "obesity", "chronic kidney disease", "heart failure", "atrial fibrillation",
           "hypertension", "breast cancer", "prostate cancer", "non-small cell lung cancer", "small cell lung cancer", "colorectal cancer",
           "alzheimer", "mild cognitive impairment", "dementia", "asthma", "copd", "major depressive disorder", "depression", "bipolar",
           "psychosis", "rheumatoid arthritis", "interstitial lung disease", "venous thromboembolism", "myocardial infarction", "stroke"}

_NEG_CUE = re.compile(
    r"\b(?:no|not|denies|denied|without|negative for|never|free of|absence of|ruled out|rules out|non|nor|neither|"
    r"no (?:known |prior |previous |personal |family )*history of|has not|have not|had not|hasn't|haven't|naive to|naïve to|"
    r"must not|should not|cannot|unable to)\b", re.I)
_SCOPE_BREAK = re.compile(r"[.;:!?]|\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bwith\b|\bwho\b|\bwhich\b", re.I)
_EXCEPT = re.compile(r"\b(?:other than|except(?: for)?|excluding|apart from|besides|aside from|unless|with the exception of|"
                     r"not including|non-)\s*(?:\w+\s+){0,3}$", re.I)


_POST_NEG = re.compile(r"\b(?:was|were|is|are|been) not (?:met|fulfilled|present|satisfied|diagnosed)\b|\bnot met\b", re.I)


def _mentions(concept: str, text: str) -> list[re.Match]:
    return list(_COMPILED[concept].finditer(text))


def _negated_at(text: str, start: int, window: int = 60) -> bool:
    """True when a negation cue precedes `start` within the same clause."""
    left = text[max(0, start - window):start]
    cut = list(_SCOPE_BREAK.finditer(left))
    if cut:
        left = left[cut[-1].end():]
    return bool(_NEG_CUE.search(left))


# ---------------------------------------------------------------------------------------------------
# Note parsing
# ---------------------------------------------------------------------------------------------------
_N = r"(\d+(?:\.\d+)?)"
LAB_PATTERNS = {
    "hba1c": rf"(?:hba1c|hb a1c|\ba1c|hemoglobin a1c|glycated ha?emoglobin)\b[^0-9\n]{{0,15}}{_N}",
    "egfr": rf"(?:\begfr\b|\bgfr\b)(?![\s-]*(?:mutat|mutant|exon|positive|negative|wild|del|l858|t790|tki))[^0-9\n]{{0,15}}{_N}",
    "bmi": rf"(?:\bbmi\b|body mass index)[^0-9\n]{{0,15}}{_N}",
    "ef": rf"(?:ejection fraction|\blvef\b|\bef\b)[^0-9\n]{{0,12}}{_N}",
    "phq9": rf"phq-?9[^0-9\n]{{0,12}}{_N}",
    "mmse": rf"\bmmse\b[^0-9\n]{{0,12}}{_N}",
    "moca": rf"\bmoca\b[^0-9\n]{{0,12}}{_N}",
    "eosinophils": rf"eosinophils?(?: count)?[^0-9\n]{{0,12}}{_N}",
    "uacr": rf"(?:\buacr\b|albumin-to-creatinine(?: ratio)?)[^0-9\n]{{0,12}}{_N}",
    "ecog": r"\becog\b(?: performance status| ps)?(?: of| score| is)?[^0-9\n]{0,4}([0-4])\b",
    "fev1_fvc": r"fev1\s*/\s*fvc(?: ratio)?[^0-9\n]{0,10}(0?\.\d+|\d+(?:\.\d+)?)",
    "fev1": rf"\bfev1\b(?!\s*/)[^0-9\n]{{0,20}}{_N}\s*%",
    "ntprobnp": r"nt-?pro-?bnp[^0-9\n]{0,12}(\d[\d,]*)",
    "psa": rf"\bpsa\b[^0-9\n]{{0,12}}{_N}",
    "ldl": rf"\bldl(?:-c)?\b[^0-9\n]{{0,12}}{_N}",
    "madrs": rf"\bmadrs\b[^0-9\n]{{0,12}}{_N}",
    "hamd": rf"(?:\bham-?d(?:-?17)?\b|hamilton depression rating scale)[^0-9\n]{{0,12}}{_N}",
    "das28": rf"\bdas-?28(?:-crp|-esr)?\b[^0-9\n]{{0,12}}{_N}",
}
# Backwards-compatible alias kept for callers that imported the old name.
NEGATION = _NEG_CUE


def _lab_value(lab: str, raw: str) -> float:
    v = float(raw.replace(",", ""))
    if lab == "fev1_fvc" and v > 1.5:
        v /= 100
    return v


def parse_note(note: str) -> PatientProfile:
    text = note.lower()
    age = re.search(r"(\d{1,3})\s*(?:-|\s)?(?:year|yo\b|y/o|yr)", text)
    sex = "female" if re.search(r"\b(female|woman|she|her|mrs|girl)\b", text) else (
        "male" if re.search(r"\b(male|man|he|his|mr|boy)\b", text) else "unknown")
    conditions, history, meds, negated = [], [], [], []
    for concept, (kind, _) in CONCEPTS.items():
        hits = _mentions(concept, note)
        if not hits:
            continue
        positive = [m for m in hits if not _negated_at(note, m.start())]
        if not positive:
            negated.append(concept)
            continue
        (meds if kind == "med" else conditions).append(concept)
        if any(re.search(r"(?:history of|prior|previous|past|s/p)\s+(?:\w+\s+){0,2}$", text[max(0, m.start() - 40):m.start()])
               for m in positive):
            history.append(concept)
    for bucket in (conditions, meds):
        for c in list(bucket):
            for parent in IMPLIES.get(c, []):
                if parent not in bucket:
                    bucket.append(parent)
    # Free-text negated phrases are kept too ("no family history of medullary thyroid carcinoma").
    for m in re.finditer(r"\b(?:no|denies|without|negative for|never)\b(?:\s+(?:known|prior|previous|personal|family|history|of|a))*\s+"
                         r"([a-z0-9 \-]+?)(?:[.,;]|$| or | and )", text):
        phrase = m.group(1).strip()
        if phrase and phrase not in negated:
            negated.append(phrase)
    labs = {k: _lab_value(k, m.group(1)) for k, p in LAB_PATTERNS.items() if (m := re.search(p, text))}
    return PatientProfile(age=int(age.group(1)) if age else None, sex=sex, conditions=conditions, history=history,
                          medications=meds, labs=labs, negated=negated)


# ---------------------------------------------------------------------------------------------------
# Numeric criteria
# ---------------------------------------------------------------------------------------------------
LAB_ALIASES: dict[str, str] = {
    "hba1c": r"\b(?:hba1c|hb a1c|a1c|glycated h(?:a)?emoglobin|glycosylated h(?:a)?emoglobin|h(?:a)?emoglobin a1c)\b",
    "egfr": r"(?-i:\b[eE]GFR\b)(?!\s*(?:mutat|exon|-?mutant|-?positive|-?negative|wild|del|L858|T790|TKI|inhibitor|amplif|alteration|status|sensiti))"
            r"|glomerular filtration rate|(?-i:\bGFR\b)",
    "bmi": r"\bbmi\b|body mass index",
    "ef": r"\blvef\b|ejection fraction|(?-i:\bEF\b)",
    "phq9": r"phq-?9",
    "mmse": r"\bmmse\b|mini[- ]mental state",
    "moca": r"\bmoca\b|montreal cognitive",
    "eosinophils": r"eosinophil",
    "uacr": r"\buacr\b|albumin[- ]?(?:to[- ])?creatinine ratio|(?-i:\bACR\b)",
    "ecog": r"\becog\b|eastern cooperative oncology group",
    "fev1_fvc": r"fev1\s*/\s*fvc",
    "fev1": r"\bfev1\b(?!\s*/)|fev\(1\)",
    "ntprobnp": r"nt-?pro-?bnp",
    "psa": r"\bpsa\b|prostate[- ]specific antigen",
    "ldl": r"\bldl(?:-c)?\b|low[- ]density lipoprotein",
    "madrs": r"\bmadrs\b|montgomery",
    "hamd": r"\bham-?d(?:-?17)?\b|hamilton depression|\bhdrs\b",
    "das28": r"\bdas-?28",
}
_ALIAS_RE = {k: re.compile(v, re.I) for k, v in LAB_ALIASES.items()}

# Longest phrases first; applied to lower-cased text.
_WORD_OPS = [
    (r"greater than or equal to|more than or equal to|equal to or greater than|equal to or more than|≥|⩾|=>|\bat least\b|"
     r"no less than|not less than|\bminimum(?: of)?\b|&gt;=", " >= "),
    (r"less than or equal to|equal to or less than|equal to or lower than|≤|⩽|=<|\bat most\b|no more than|not more than|"
     r"no greater than|not greater than|not exceeding|\bmaximum(?: of)?\b|\bup to\b|&lt;=", " <= "),
    (r"greater than|more than|higher than|\babove\b|\bover\b|\bexceeding\b|in excess of|&gt;|＞", " > "),
    (r"less than|lower than|fewer than|\bbelow\b|\bunder\b|&lt;|＜", " < "),
]
_WORD_OPS = [(re.compile(p, re.I), r) for p, r in _WORD_OPS]
_UNITS = re.compile(r"m[lL]/min(?:/| per )1\.73\s*m(?:\^?2|²)|/1\.73\s*m(?:\^?2|²)|m[lL]/min|kg/m(?:\^?2|²)|kg/m\b|cells/(?:µ|μ|u|m)l|"
                    r"/(?:µ|μ|u)l|/mm(?:3|\^3|³)|\bpg/ml\b|\bng/ml\b|\bmg/g\b|\bmg/dl\b|\bmmol/l\b|\bpoints?\b|\bpercent\b|%|predicted", re.I)
_POSTFIX_GE = re.compile(r"(\d+(?:\.\d+)?)\s*((?:%|kg/m\^?2|kg/m²|m[lL]/min(?:/1\.73\s*m\^?2)?|points?|years?(?: of age| old)?|yrs?)?)\s*(?:or|and|&)\s*(?:greater|more|higher|above|over|older|up)\b", re.I)
_POSTFIX_LE = re.compile(r"(\d+(?:\.\d+)?)\s*((?:%|kg/m\^?2|kg/m²|m[lL]/min(?:/1\.73\s*m\^?2)?|points?|years?(?: of age| old)?|yrs?)?)\s*(?:or|and|&)\s*(?:less|lower|below|fewer|under|younger)\b", re.I)
_NUMV = r"(\d+(?:\.\d+)?)"
_RANGE = re.compile(rf"(?:between|from|of|range)?\s*{_NUMV}\s*(mmol/mol)?\s*(?:-|to|and|–)\s*{_NUMV}\s*(mmol/mol)?", re.I)
_RANGE_STRICT = re.compile(rf"\bbetween\s*{_NUMV}\s*(mmol/mol)?\s*(?:and|-|to)\s*{_NUMV}\s*(mmol/mol)?|{_NUMV}\s*(mmol/mol)?\s*(?:-|–|to)\s*{_NUMV}\s*(mmol/mol)?", re.I)
_CMP = re.compile(rf"(>=|<=|>|<|=)\s*{_NUMV}\s*(mmol/mol|x\s*10\^?9|×\s*10\^?9|10\^9|/nl|g/l)?", re.I)
_ENUM = re.compile(r"\b([0-4])\s*(?:,\s*[0-4]\s*)*(?:,?\s*(?:or|and|to|-)\s*([0-4]))\b")


@dataclass
class Constraint:
    lab: str
    op: str  # ">=", "<=", ">", "<", "range"
    lo: float
    hi: float | None = None

    def holds(self, v: float) -> bool:
        return {">=": v >= self.lo, "<=": v <= self.lo, ">": v > self.lo, "<": v < self.lo, "=": v == self.lo,
                "range": self.hi is not None and self.lo <= v <= self.hi}[self.op]

    def describe(self) -> str:
        return f"[{self.lo:g}, {self.hi:g}]" if self.op == "range" else f"{self.op}{self.lo:g}"


def normalize_criterion(text: str) -> str:
    """Unescape markdown, canonicalise comparators and drop units so thresholds are easy to read (case is kept:
    `eGFR` vs the `EGFR` gene matters)."""
    t = re.sub(r"\\([<>=*\-])", r"\1", text)
    t = t.replace("–", "-").replace("—", "-").replace("−", "-").replace("·", ".")
    t = _POSTFIX_GE.sub(lambda m: f">= {m.group(1)} {m.group(2)}", t)
    t = _POSTFIX_LE.sub(lambda m: f"<= {m.group(1)} {m.group(2)}", t)
    for pat, rep in _WORD_OPS:
        t = pat.sub(rep, t)
    t = _UNITS.sub(" ", t)
    t = re.sub(r"(\d),(\d{3})\b", r"\1\2", t)
    return re.sub(r"\s+", " ", t).strip()


def _convert(lab: str, value: float, unit: str | None) -> float:
    unit = (unit or "").lower().replace(" ", "")
    if lab == "hba1c" and unit == "mmol/mol":
        return round(value / 10.929 + 2.15, 2)  # IFCC mmol/mol -> NGSP %
    if lab == "eosinophils" and unit and value < 20:
        return value * 1000  # x10^9/L -> cells/uL
    if lab == "fev1_fvc" and value > 1.5:
        return value / 100
    return value


def _window_constraints(lab: str, window: str) -> list[tuple[Constraint, str]]:
    """Constraints in the text right after a lab mention, each with the connector text that preceded it."""
    out: list[tuple[Constraint, str]] = []
    if lab == "ecog" and (m := _ENUM.search(window[:40])) and not re.search(r"[<>]", window[: m.start()]):
        nums = [int(x) for x in re.findall(r"[0-4]", m.group(0))]
        return [(Constraint(lab, "range", min(nums), max(nums)), "")]
    pos = 0
    while pos < len(window):
        cands = []
        if (r := _RANGE_STRICT.search(window, pos)) is not None:
            cands.append(("range", r))
        if (c := _CMP.search(window, pos)) is not None:
            cands.append(("cmp", c))
        if not cands:
            break
        kind, m = min(cands, key=lambda x: x[1].start())
        connector = window[pos:m.start()]
        if out and re.search(r"[a-z]{4,}", connector.lower().replace(" and ", " ").replace(" or ", " ")) and len(connector) > 25:
            break  # drifted to an unrelated number
        if not out and m.start() > 45:
            break
        if kind == "range":
            g = m.groups()
            lo_raw, lo_u, hi_raw, hi_u = (g[0], g[1], g[2], g[3]) if g[0] is not None else (g[4], g[5], g[6], g[7])
            unit = lo_u or hi_u
            lo, hi = _convert(lab, float(lo_raw), unit), _convert(lab, float(hi_raw), unit)
            if lo > hi:
                break
            out.append((Constraint(lab, "range", lo, hi), connector))
        else:
            out.append((Constraint(lab, m.group(1), _convert(lab, float(m.group(2)), m.group(3))), connector))
        pos = m.end()
    if lab == "hba1c":  # "HbA1c >= 53 mmol/mol (7.0%)": prefer the % reading when both are given
        out = [(c, k) for c, k in out if c.lo <= 20 or c.op == "range" and c.hi <= 20] or out
    return out


_AGE_CTX = re.compile(r"\bage[ds]?\b|years? of age|years? old|\byrs? old|\bolder\b|\badults?\b", re.I)
_AGE_NOT = re.compile(r"duration|diagnos|history|since|ago|pack|smok|follow|survival|life expectancy|for >=|for <=|for >|for <|within|prior|onset|treated|month|week", re.I)


def _age_constraints(c: str) -> list[Constraint]:
    c = c.lower()
    explicit = bool(_AGE_CTX.search(c))
    if not explicit and not re.search(r"(?:>=|<=|>|<)\s*\d{1,3}\s*(?:years?|yrs?)\b", c):
        return []
    if not explicit and _AGE_NOT.search(c):
        return []
    out = []
    for m in re.finditer(r"\bage[ds]?\b\s*(?:of\s*|:|is\s*)?(?:between\s*)?(\d{1,3})\s*(?:-|to|and)\s*(\d{1,3})", c):
        out.append(Constraint("age", "range", float(m.group(1)), float(m.group(2))))
    for m in re.finditer(r"(?:\bage[ds]?\b\s*(?:of\s*|:|is\s*)?|^|[\s(,])(>=|<=|>|<)\s*(\d{1,3})\s*(?:years?|yrs?|y)?\b(?:\s*(?:of age|old))?", c):
        ctx = c[max(0, m.start() - 30): m.end() + 15]
        has_unit = bool(re.match(r"\s*(?:years?|yrs?|y)\b", c[m.end(2):]))
        if (has_unit or _AGE_CTX.search(ctx)) and not _AGE_NOT.search(c[max(0, m.start() - 25): m.start()]):
            out.append(Constraint("age", m.group(1), float(m.group(2))))
    if not out:
        for m in re.finditer(r"(\d{1,3})\s*(?:-|to)\s*(\d{1,3})\s*years?(?: of age| old)?", c):
            if not _AGE_NOT.search(c):
                out.append(Constraint("age", "range", float(m.group(1)), float(m.group(2))))
    return out


def _numeric_check(criterion: str, labs: dict[str, float], kind: str = "inclusion", age: int | None = None) -> tuple[bool, str] | None:
    """Evaluate every numeric threshold in the criterion that the patient has a value for.

    Inclusion criteria combine labs with AND, exclusion criteria with OR (they are usually lists of
    disqualifying values); repeated thresholds on one lab joined by "or" are OR-ed. Returns None when no
    threshold could be evaluated, or when an inclusion depends on a value the note does not contain.
    """
    c = normalize_criterion(criterion)
    mentions = sorted(((m.start(), m.end(), lab) for lab, rx in _ALIAS_RE.items() for m in rx.finditer(c)), key=lambda x: x[0])
    per_lab: dict[str, list[tuple[Constraint, str]]] = {}
    for i, (_, end, lab) in enumerate(mentions):
        stop = next((s for s, _, other in mentions[i + 1:] if other != lab and s > end), len(c))
        window = c[end: min(stop, end + 90)]
        for con, conn in _window_constraints(lab, window):
            bucket = per_lab.setdefault(lab, [])
            if all((con.op, con.lo, con.hi) != (o.op, o.lo, o.hi) for o, _ in bucket):  # "eGFR" + "glomerular filtration rate"
                bucket.append((con, conn))
    if age is not None:
        age_cons = _age_constraints(c)
        if age_cons:
            per_lab["age"] = [(x, "") for x in age_cons]
    if not per_lab:
        return None
    n_cons = sum(len(v) for v in per_lab.values())
    residual = _count_thresholds(c) > n_cons  # thresholds on things we do not track (durations, doses, other labs)
    values = dict(labs)
    if age is not None:
        values["age"] = float(age)
    verdicts, evidence, missing = [], [], []
    for lab, cons in per_lab.items():
        if lab not in values:
            missing.append(lab)
            continue
        v = values[lab]
        ok, desc = cons[0][0].holds(v), cons[0][0].describe()
        for con, conn in cons[1:]:
            if " or " in f" {conn.lower()} ":
                ok, desc = ok or con.holds(v), f"{desc} or {con.describe()}"
            else:
                ok, desc = ok and con.holds(v), f"{desc} & {con.describe()}"
        verdicts.append(ok)
        evidence.append(f"{lab}={v:g} vs {desc}")
    if not verdicts:
        return None
    if kind == "exclusion":
        result = any(verdicts)
        if not result and missing:
            evidence.append("no value for " + ", ".join(missing))
        return result, "; ".join(evidence)
    if not all(verdicts):
        return False, "; ".join(evidence)
    if missing or residual:
        return None
    return True, "; ".join(evidence)


def _count_thresholds(c: str) -> int:
    spans = [m.span() for m in _RANGE_STRICT.finditer(c)]
    spans += [m.span() for m in _CMP.finditer(c) if not any(a <= m.start() < b for a, b in spans)]
    return len(spans)


def has_unchecked_threshold(criterion: str) -> bool:
    """True when the criterion carries a numeric threshold (">= 3 months", "< 5 years") the engine did not evaluate."""
    c = normalize_criterion(criterion)
    return _count_thresholds(c) > 0


# ---------------------------------------------------------------------------------------------------
# Criterion assessment
# ---------------------------------------------------------------------------------------------------
_ADMIN = re.compile(r"informed consent|consent form|willing|willingness|able to (?:comply|understand|read|attend|provide)|comply with|"
                    r"contracept|birth control|sterili[sz]|life expectancy|signed|agree to|available for|access to|"
                    r"\bfluent\b|\bspeak(?:s|ing)?\b|\bliterate\b|\blanguage\b|communicat\w* (?:in|effectively)|\b(?:english|french|spanish|"
                    r"german|italian|mandarin|chinese|danish|dutch|swedish|japanese|korean)[- ]speaking|\bread and write\b|\bsmartphone\b|"
                    r"internet access|\bresid(?:e|ent|ing) in\b|\bavailable to\b|follow-up visits|study visits|"
                    r"investigator'?s? (?:opinion|judgment|judgement)|opinion of the investigator|"
                    r"participat\w+ in (?:another|other|any other) (?:clinical )?(?:study|trial)|investigational (?:drug|product|agent)", re.I)
_GENERIC = set("patients patient participants participant subjects subject individuals people adults adult study trial criteria "
               "diagnosis diagnosed documented history treatment treated therapy years months weeks prior current currently "
               "least screening baseline confirmed clinical evidence medical defined according following including either "
               "known previous received receiving visit randomization enrollment enrolment eligible inclusion exclusion "
               "should would could their there which where those these other within".split())


_QUALIFIER = re.compile(r"\b(?:uncontrolled|poorly controlled|inadequately controlled|severe|acute|decompensated|unstable|exacerbations?|"
                        r"hospitali[sz]\w*|within|nyha|class (?:i{1,3}v?|iv|[1-4])|stage|grade|requiring|recent|active|symptomatic|"
                        r"untreated|progressive)\b", re.I)


def is_administrative(criterion: str) -> bool:
    return bool(_ADMIN.search(criterion))


def _patient_truth(concept: str, patient: PatientProfile) -> bool | None:
    facts = set(patient.conditions) | set(patient.history) | set(patient.medications)
    if concept in facts:
        return True
    if concept in patient.negated or any(concept in n for n in patient.negated):
        return False
    for a, b in MUTEX:
        if (concept == a and b in facts) or (concept == b and a in facts):
            return False
    return None


def _criterion_concepts(criterion: str) -> list[tuple[str, bool, int]]:
    """(concept, negated_in_criterion, position) for concepts mentioned in the criterion, skipping exceptions."""
    out = []
    for concept in CONCEPTS:
        rx = _CRITERION_PATTERNS.get(concept, _COMPILED[concept])
        for m in rx.finditer(criterion):
            left = criterion[max(0, m.start() - 45):m.start()]
            if _EXCEPT.search(left):
                continue
            right = _SCOPE_BREAK.split(criterion[m.end():m.end() + 70], maxsplit=1)[0]
            post_neg = bool(_POST_NEG.search(right))  # "the diagnostic standard of dementia was not met"
            out.append((concept, _negated_at(criterion, m.start(), window=50) or post_neg, m.start()))
            break
    # drop a generic concept when a more specific one covers the same span ("her2-low" vs "her2 negative")
    spans = {c: p for c, _, p in out}
    return [x for x in out if not any(x[0] in IMPLIES.get(o, []) and abs(spans[o] - x[2]) < 15 for o in spans if o != x[0])]


_SEX_ONLY = re.compile(r"^(?:(?:biological(?:ly)?|assigned)\s+)?(?P<sex>males?|men|females?|women|post-?menopausal women|pre-?menopausal women)"
                       r"(?:\s+(?:sex|gender|participants|patients|subjects|only|aged?\b.*|>=.*|\d.*))?\.?$", re.I)


def _sex_check(criterion: str, patient: PatientProfile) -> tuple[bool, str] | None:
    m = _SEX_ONLY.match(normalize_criterion(criterion).strip(" .;"))
    if not m or patient.sex == "unknown":
        return None
    want = "female" if re.match(r"(?:post-?|pre-?)?(?:menopausal )?(?:female|wom)", m.group("sex"), re.I) else "male"
    return patient.sex == want, f"note: {patient.sex}"


def heuristic_assess(criterion: str, kind: str, patient: PatientProfile, note: str) -> CriterionResult:
    numeric = _numeric_check(criterion, patient.labs, kind, patient.age)
    if numeric is not None:
        ok, ev = numeric
        return CriterionResult(criterion=criterion, kind=kind, verdict="met" if ok else "not_met", evidence=ev)
    if (sex := _sex_check(criterion, patient)) is not None and not re.search(r"\bmenopaus", criterion, re.I):
        return CriterionResult(criterion=criterion, kind=kind, verdict="met" if sex[0] else "not_met", evidence=sex[1])
    result = _concept_or_keyword(criterion, kind, patient, note)
    if kind == "inclusion" and result.verdict == "met" and has_unchecked_threshold(criterion):
        # "T2DM with a duration of < 5 years": the diagnosis matches, the threshold is not checked -> human verifies
        return CriterionResult(criterion=criterion, kind=kind, verdict="unknown", evidence=result.evidence + "; threshold not checked")
    return result


def _concept_or_keyword(criterion: str, kind: str, patient: PatientProfile, note: str) -> CriterionResult:
    concepts = _criterion_concepts(criterion)
    if concepts:
        truths = []
        for concept, neg, _ in concepts:
            t = _patient_truth(concept, patient)
            truths.append((concept, None if t is None else (t != neg), t))
        known = [(c, v, t) for c, v, t in truths if v is not None]
        disjunctive = bool(re.search(r"\bor\b|\band/or\b|\beither\b", criterion, re.I)) and len(concepts) > 1
        if known:
            hits = [c for c, v, _ in known if v]
            misses = [c for c, v, _ in known if not v]
            unknowns = [c for c, v, _ in truths if v is None]

            def why(cs: list[str]) -> str:
                parts = []
                for c in cs:
                    t = next(t for x, _, t in truths if x == c)
                    parts.append(f"note mentions '{c}'" if t else f"note negates '{c}'" if c in patient.negated or any(c in n for n in patient.negated)
                                 else f"incompatible with note ('{c}')" if t is False else f"'{c}' not in note")
                return "; ".join(parts)

            if kind == "exclusion" and hits and (disjunctive or (not misses and not unknowns)) and _QUALIFIER.search(criterion):
                # "Uncontrolled heart failure (NYHA IV)" for a patient with heart failure: the base condition is present,
                # the qualifier usually is not documented -> a human decides
                return CriterionResult(criterion=criterion, kind=kind, verdict="unknown",
                                       evidence=why(hits) + "; check qualifier")
            if disjunctive:
                if hits:
                    return CriterionResult(criterion=criterion, kind=kind, verdict="met", evidence=why(hits))
                if not unknowns:
                    return CriterionResult(criterion=criterion, kind=kind, verdict="not_met", evidence=why(misses))
            else:
                if misses:
                    return CriterionResult(criterion=criterion, kind=kind, verdict="not_met", evidence=why(misses))
                if not unknowns:
                    return CriterionResult(criterion=criterion, kind=kind, verdict="met", evidence=why(hits))
            if kind == "exclusion" and hits:
                # part of an exclusion is present, the qualifier is not documented: a human must look
                return CriterionResult(criterion=criterion, kind=kind, verdict="unknown",
                                       evidence=why(hits) + "; qualifier not documented: " + ", ".join(unknowns))
    # Exclusions that are never mentioned are assumed absent; inclusions stay unknown for human review.
    if kind == "exclusion":
        return CriterionResult(criterion=criterion, kind=kind, verdict="not_met", evidence="not mentioned in note")
    if is_administrative(criterion):
        return CriterionResult(criterion=criterion, kind=kind, verdict="unknown", evidence="administrative: confirm at screening")
    c = criterion.lower()
    note_l = note.lower()
    words = sorted({w for w in re.findall(r"[a-z]{5,}", c) if w not in _GENERIC})
    if words and len(words) <= 8:
        overlap = sum(w in note_l for w in words) / len(words)
        if overlap >= 0.5 and sum(w in note_l for w in words) >= min(2, len(words)):
            return CriterionResult(criterion=criterion, kind=kind, verdict="met", evidence="keyword overlap with note")
    return CriterionResult(criterion=criterion, kind=kind, verdict="unknown", evidence="insufficient information")
