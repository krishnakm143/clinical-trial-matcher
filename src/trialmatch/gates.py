"""Requirement gates: the safety rule that sits on top of every criterion verdict (heuristic *or* LLM).

Many real inclusion criteria name a base disease plus a hard requirement: "*metastatic* HR+ breast cancer",
"NSCLC *with EGFR mutations*", "*current hospitalisation* for AECOPD", "*inadequate response* to methotrexate".
Matching the disease alone is not enough. For every hard requirement found in an inclusion criterion (or in
the trial title, which often carries the target population), the gate asks the note:

    confirms   -> the requirement is satisfied; the verdict is left alone
    contradicts-> `not_met`                       (e.g. "early-stage" vs "metastatic")
    silent     -> `unknown` with `critical=True`  (e.g. "ALK positive" and the note never mentions ALK)

`decide()` turns any critical unknown into `needs_review`: a trial is never recommended past a requirement
the note does not confirm. The gate only ever *downgrades* a verdict (met -> unknown/not_met,
unknown -> not_met); it never upgrades one.

Families: disease setting (late / early / recency of diagnosis), biomarkers and histology, treatment history
(prior therapy required / treatment-naive required), acuity (current admission / clinically stable),
staging scales (NYHA, CKD stage, GOLD), RA disease activity, CDR, metastatic site and treatment plans.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .models import CriterionResult, PatientProfile
from .parsing import _negated_at

Check = tuple[str, str]  # ("confirm" | "contradict" | "unknown", evidence)
_I = re.I


def _rx(p: str) -> re.Pattern:
    return re.compile(p, _I)


def _pos(rx: re.Pattern, text: str) -> re.Match | None:
    """First mention of `rx` in `text` that is not negated in its clause."""
    return next((m for m in rx.finditer(text) if not _negated_at(text, m.start())), None)


def _neg(rx: re.Pattern, text: str) -> re.Match | None:
    return next((m for m in rx.finditer(text) if _negated_at(text, m.start())), None)


def _verdict(confirm: bool, contradict: bool, name: str, ok: str = "", bad: str = "") -> Check:
    if confirm and not contradict:
        return "confirm", f"{name}: {ok}" if ok else name
    if contradict and not confirm:
        return "contradict", f"{name}: {bad}" if bad else f"{name}: contradicted by note"
    return "unknown", f"{name}: not documented in note"


# ---------------------------------------------------------------------------------------------------
# Disease setting
# ---------------------------------------------------------------------------------------------------
C_META = _rx(r"\bmetastatic\b(?!\s+to\b)|\bstage\s*iv\b|\bdistant metastas[ie]s\b|\bm1\b")
C_ADV = _rx(r"\badvanced\b|\bunresectable\b|\binoperable\b|\brecurrent\b|\brelapsed\b|\brefractory\b|\bstage\s*iii[bc]\b")
C_EARLY = _rx(r"\bearly[- ]stage\b|\bresectable\b|\boperable\b|\blocali[sz]ed\b|\badjuvant\b|\bneoadjuvant\b|"
              r"\bnon-?metastatic\b|\bcurative(?:[- ]intent)?\b|\bcomplete(?:ly)? resect\w*|\bpost-?operative\b|"
              r"\bresected\b|\bstage\s*(?:i|ia|ib|ii|iia|iib)\s*(?:-|–|to|or|/|,)\s*(?:ii|iia|iib|iii|iiia)\b")
N_META = _rx(r"\bmetasta(?:tic|sis|ses)\b|\bstage\s*iv\b|\bmets\b|\bmcrpc\b|\bm[hc]spc\b")
N_ADV = _rx(r"\badvanced\b|\bunresectable\b|\binoperable\b|\brecurren\w*|\brelapsed\b|\brefractory\b|"
            r"\bstage\s*iii[bc]?\b|progress(?:ed|ion|ing) (?:on|after|despite)|castration[- ]resistant")
N_EARLY = _rx(r"\bearly[- ]stage\b|\blocali[sz]ed\b|\bstage\s*(?:0|i|ia|ib|ii|iia|iib|iiia|[12])\b|\badjuvant\b|"
              r"after (?:a |an )?(?:mastectomy|lumpectomy|resection|prostatectomy|surgery)|\bresected\b|"
              r"complete(?:ly)? resect\w*|\bnon-?metastatic\b")
N_NO_META = _rx(r"\bno (?:evidence of )?(?:distant )?metasta\w*|\bnon-?metastatic\b|\bm0\b")


def _setting(text: str, note: str) -> Check | None:
    want_meta = bool(_pos(C_META, text))
    want_adv = bool(_pos(C_ADV, text))
    want_early = bool(_pos(C_EARLY, text))
    if not (want_meta or want_adv or want_early):
        return None
    meta = bool(_pos(N_META, note))
    adv = meta or bool(_pos(N_ADV, note))
    early = bool(_pos(N_EARLY, note)) and not meta
    no_meta = bool(N_NO_META.search(note)) and not meta
    if want_early and not (want_meta or want_adv):
        return _verdict(early, adv and not early, "early/localised disease required",
                        "note documents early disease", "note documents advanced/metastatic disease")
    confirm = (want_meta and meta) or (want_adv and adv)
    contradict = early or (want_meta and not want_adv and (no_meta or (adv and not meta)))
    if want_early:  # "resectable or metastatic": either setting is acceptable
        confirm = confirm or early
        contradict = contradict and not early
    return _verdict(confirm, contradict, "advanced/metastatic disease required",
                    "note documents it", "note documents earlier-stage or non-metastatic disease")


C_RECENT = _rx(r"newly diagnosed|recently diagnosed|new(?:ly)?[- ]onset|"
               r"(?:time since|duration (?:of|since))\s+(?:the\s+)?(?:initial\s+|first\s+)?(?:diagnosis|t2d\w*|diabetes|disease)"
               r"[^.;]{0,40}?(?:not exceed|within|less than|<|≤|no more than|up to|shorter than)\D{0,12}(\d+)\s*(months?|weeks?|days?)|"
               r"diagnosed (?:within|in) the (?:last|past) (\d+) (months?|weeks?|days?)")
N_RECENT = _rx(r"newly diagnosed|new diagnosis|recently diagnosed|new[- ]onset")
N_DX_AGO = _rx(r"diagnosed (\d+|one|two|three|four|five|six) (days?|weeks?|months?|years?) ago")
N_LONG = _rx(r"\bfor (?:\d+|many|several) years\b|long[- ]standing|\d+[- ]years? (?:history|duration)|"
             r"diagnosed in (?:19|20)\d\d|for over (?:a|\d+) years?")
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def _days(n: str, unit: str) -> float:
    k = float(_WORDS.get(n.lower(), n) if not n.isdigit() else n)
    u = unit.lower()
    return k * (1 if u.startswith("day") else 7 if u.startswith("week") else 30.4 if u.startswith("month") else 365)


def _recency(text: str, note: str) -> Check | None:
    m = C_RECENT.search(text)
    if not m:
        return None
    nums = [g for g in m.groups() if g]
    limit = _days(nums[0], nums[1]) if len(nums) >= 2 else 92.0  # "newly diagnosed": ~3 months
    if (ago := N_DX_AGO.search(note)) is not None:
        d = _days(ago.group(1), ago.group(2))
        return _verdict(d <= limit, d > limit, "recent diagnosis required", f"diagnosed {ago.group(0)[10:]}",
                        f"note: {ago.group(0)}")
    return _verdict(bool(_pos(N_RECENT, note)), bool(N_LONG.search(note)), "recent diagnosis required",
                    "note says newly diagnosed", "note documents a long-standing diagnosis")


# ---------------------------------------------------------------------------------------------------
# Biomarkers and histology
# ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Marker:
    name: str
    crit: re.Pattern
    pos: re.Pattern
    neg: re.Pattern


def _gene(sym: str, extra_crit: str = "") -> Marker:
    g = rf"(?-i:\b{sym}[12]?\b)"
    tail = r"(?:mutat\w*|mutant|deletion|insertion|positive|fusion|rearrang\w*|amplif\w*|alteration|v600e?|g12c|" \
           r"carrier|deficien\w*|high|l858r|exon \d+|\+)"
    return Marker(
        sym,
        _rx(rf"{g}[- ]?(?:\w+[- ]){{0,2}}?{tail}|{tail}[- ](?:\w+ ){{0,2}}?{g}|(?:with|harbou?ring|carrying) (?:an? )?{g}"
            rf"|germline {g}|{g}[- ]?mutated" + (f"|{extra_crit}" if extra_crit else "")),
        _rx(rf"{g}[- ]?(?:\w+[- ]){{0,2}}?{tail}|harbou?ring (?:an? )?{g}|{g}[- ]?mutated|exon (?:19|20|21) (?:deletion|insertion)"
            if sym == "EGFR" else rf"{g}[- ]?(?:\w+[- ]){{0,2}}?{tail}|harbou?ring (?:an? )?{g}|{g}[- ]?mutated"),
        _rx(rf"\bno {g}|{g}[- ](?:wild[- ]type|negative|wt|not detected)\b|without (?:an? )?{g}|{g} (?:testing|test) (?:was )?negative"),
    )


MARKERS = [
    _gene("EGFR", r"(?-i:\bEGFR\b)[- ]?tkis?\b|egfr[- ]tyrosine kinase inhibitor"),
    _gene("ALK"), _gene("ROS1"), _gene("BRAF"), _gene("KRAS"), _gene("RET"), _gene("NTRK"),
    _gene("BRCA"), _gene("PIK3CA"), _gene("ESR1"), _gene("IDH"), _gene("FLT3"), _gene("HRR"),
    Marker("non-squamous histology", _rx(r"\bnon-?squamous\b"),
           _rx(r"adenocarcinoma|\bnon-?squamous\b|large[- ]cell"), _rx(r"(?<!non-)(?<!non)\bsquamous\b")),
    Marker("squamous histology", _rx(r"(?<!non-)(?<!non)\bsquamous\b(?!\s+cell carcinoma of the skin)"),
           _rx(r"(?<!non-)(?<!non)\bsquamous\b"), _rx(r"adenocarcinoma|\bnon-?squamous\b")),
]
C_PDL1 = _rx(r"pd-?l1\b[^.;]{0,40}?(?:>=|≥|>|at least|of|tps|cps|positive|expression|high)\s*(\d+)?")
N_PDL1 = _rx(r"pd-?l1\b[^0-9.;]{0,15}(\d+)\s*%")


def _markers(text: str, note: str) -> list[Check]:
    out = []
    for mk in MARKERS:
        m = _pos(mk.crit, text) or mk.crit.search(text)
        if not m:
            continue
        required_absent = _negated_at(text, m.start())
        has, lacks = bool(_pos(mk.pos, note)), bool(mk.neg.search(note))
        if required_absent:
            out.append(_verdict(lacks, has, f"no {mk.name} alteration required", "note: absent", "note: present"))
        else:
            out.append(_verdict(has, lacks, f"{mk.name} required", "note: present", "note: absent"))
    if (m := C_PDL1.search(text)) and not _negated_at(text, m.start()):
        val = N_PDL1.search(note)
        if val and m.group(1):
            ok = float(val.group(1)) >= float(m.group(1))
            out.append(_verdict(ok, not ok, f"PD-L1 >= {m.group(1)}% required", f"note: {val.group(1)}%",
                                f"note: {val.group(1)}%"))
        else:
            out.append(_verdict(bool(val or re.search(r"pd-?l1[- ](?:positive|high)", note, _I)),
                                bool(re.search(r"pd-?l1[- ]negative", note, _I)), "PD-L1 expression required"))
    return out


# ---------------------------------------------------------------------------------------------------
# Treatment history and plans
# ---------------------------------------------------------------------------------------------------
C_PRIOR = _rx(r"previously treated|prior (?:systemic |anti-?\w+ )?(?:treatment|therapy|therapies|line|regimen)s?\b|"
              r"(?:at least|>=|≥) ?(?:one|1|two|2) (?:prior )?(?:lines?|regimens?)|progress\w* (?:on|after|following|during)|"
              r"after failure of|failure of|failed (?:at least|>=|≥|one|two|prior|previous|\d|treatment|therapy)|"
              r"inadequate (?:response|control)|insufficient response|loss of response|intoleran\w* (?:to|of)|"
              r"refractory to|resistant to|relapsed (?:on|after|following)|\b(?:second|third|later)[- ]line\b|"
              r"\bpre-?treated\b|(?:had|have) (?:taken|received)|(?:undergone|received) (?:prior )?(?:treatment|therapy)")
C_NAIVE = _rx(r"treatment[- ]na[iï]ve|\buntreated\b|previously untreated|\w+[- ]na[iï]ve\b|na[iï]ve to|"
              r"(?:no|without) (?:prior|previous) (?:systemic |anti-?\w+ )?(?:therapy|treatment|chemotherapy|medication)s?\b|"
              r"not (?:previously )?(?:received|been treated)|first[- ]line\b")
N_PRIOR = _rx(r"progress(?:ed|ion|ing) (?:on|after|despite)|inadequate (?:response|control)|partial response|loss of response|"
              r"\bfailed\b|\brefractory\b|intoleran\w*|previously treated|\bprior \w+|\bafter \w+|\bcompleted\b|"
              r"\bstarted\b|\binitiated\b|\bcurrently (?:on|receiving|taking)\b|\bs/p\b|status post|\breceived\b|"
              r"\bon (?:\w+[ /-]){0,3}(?:\d+ ?(?:mg|units|mcg)|therapy|inhalers?)\b|\bon\b \w+(?:mab|nib|lib|tide|zumab|"
              r"formin|gliptin|flozin|pril|sartan|olol|statin|parin|xaban|lutamide|ciclib|rozole|sone)\b")
N_NAIVE = _rx(r"treatment[- ]na[iï]ve|\buntreated\b|not yet treated|\b\w+[- ]na[iï]ve\b|na[iï]ve to|"
              r"no (?:prior|previous) (?:\w+ )?(?:therapy|treatment|systemic|medications?)|never (?:been )?treated")


def _treatment(text: str, note: str) -> list[Check]:
    out = []
    if (m := C_NAIVE.search(text)) and not _negated_at(text, m.start()) or C_NAIVE.search(text) and re.search(
            r"\b(?:no|without) (?:prior|previous)", text, _I):
        out.append(_verdict(bool(N_NAIVE.search(note)), bool(_pos(N_PRIOR, note)) and not N_NAIVE.search(note),
                            "treatment-naive required", "note: untreated", "note documents prior therapy"))
    elif (m := C_PRIOR.search(text)) and not _negated_at(text, m.start()):
        out.append(_verdict(bool(_pos(N_PRIOR, note)) and not N_NAIVE.search(note), bool(N_NAIVE.search(note)),
                            "prior therapy / treatment failure required", "note documents prior therapy",
                            "note says treatment-naive"))
    return out


C_PLAN = _rx(r"scheduled (?:to|for)|planned (?:to|for)|plann\w+ to (?:receive|undergo|start|initiate)|candidate for|"
             r"indication for|eligible for (?:treatment|therapy|surgery|radi\w+)|about to (?:start|begin|receive)|"
             r"initiat\w* (?:on |with )?(?:anti|treatment|therapy)|due to (?:start|begin|receive|undergo)|"
             r"\bwill (?:receive|undergo|start)\b")
N_PLAN = _rx(r"\bscheduled\b|\bplanned\b|\bplan(?:s|ning)? to (?:start|begin|receive|undergo)|referred for|"
             r"\bwill (?:start|begin|undergo|receive)\b|candidate for|\bindicated\b|about to")


_JUDGEMENT = _rx(r"opinion of the investigator|investigator'?s? (?:opinion|judge?ment)|in the (?:opinion|judge?ment) of|suitable candidate")


def _plan(text: str, note: str) -> Check | None:
    m = C_PLAN.search(text)
    if not m or _negated_at(text, m.start()) or _JUDGEMENT.search(text):
        return None  # "a suitable candidate, in the opinion of the investigator" is screening judgement, not a plan
    return _verdict(bool(_pos(N_PLAN, note)), False, "planned/indicated treatment required")


# ---------------------------------------------------------------------------------------------------
# Acuity, staging scales, disease activity
# ---------------------------------------------------------------------------------------------------
C_ACUTE = _rx(r"current(?:ly)? hospitali[sz]\w*|hospitali[sz]ed (?:for|with|due to) (?:an? )?acute|"
              r"within \d+ (?:hours?|h|days?) (?:of|post|after|from) (?:the )?(?:hospital )?admission|"
              r"acute(?:ly)? decompensat\w*|\binpatients?\b|admitted (?:to|for|with)|"
              r"\bacute exacerbation\b(?![^.;]{0,30}(?:in the (?:last|past)|within the (?:last|past)|history))")
N_ACUTE = _rx(r"\badmitted\b|currently hospitali|\binpatient\b|acute(?:ly)? (?:decompensat|exacerbat)\w*|presents? with (?:an? )?acute")
C_STABLE = _rx(r"chronic(?:ally)? stable|clinically stable|stable (?:heart failure|disease|condition|copd|asthma|angina)")
N_STABLE = _rx(r"\bstable\b|well[- ]controlled")
N_UNSTABLE = _rx(r"acute(?:ly)? decompensat\w*|\badmitted\b|hospitali[sz]ed\b[^.;]{0,40}(?:\d+ (?:days?|weeks?|months?) ago|last (?:week|month))")


def _acuity(text: str, note: str) -> list[Check]:
    out = []
    if (m := C_ACUTE.search(text)) and not _negated_at(text, m.start()):
        out.append(_verdict(bool(_pos(N_ACUTE, note)), False, "current acute episode / admission required"))
    if (m := C_STABLE.search(text)) and not _negated_at(text, m.start()):
        out.append(_verdict(bool(_pos(N_STABLE, note)), bool(N_UNSTABLE.search(note)), "clinically stable disease required",
                            "note: stable", "note documents an acute or recent decompensation"))
    return out


_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "iva": 4, "ivb": 4, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
_LIST = r"((?:\b(?:iv[ab]?|v|i{1,3}|[1-5])\b\s*(?:,|or|and|to|-|–|/|\s)\s*)*\b(?:iv[ab]?|v|i{1,3}|[1-5])\b)"


def _classes(s: str) -> set[int]:
    toks = re.findall(r"\biv[ab]?\b|\bv\b|\bi{1,3}\b|\b[1-5]\b", s.lower())
    vals = [_ROMAN[t] for t in toks if t in _ROMAN]
    if re.search(r"(?:-|–|\bto\b)", s) and len(vals) == 2:
        return set(range(min(vals), max(vals) + 1))
    return set(vals)


def _scale(text: str, note: str, crit: str, note_rx: str, name: str) -> Check | None:
    m = re.search(crit + r"\s*(?:class(?:es)?|stage|grade|group)?\s*" + _LIST, text, _I)
    if not m:
        return None
    want = _classes(m.group(1))
    n = re.search(note_rx, note, _I)
    if not want:
        return None
    if not n:
        return _verdict(False, False, f"{name} {sorted(want)} required")
    have = _classes(n.group(1))
    if not have:
        return _verdict(False, False, f"{name} {sorted(want)} required")
    ok = bool(have & want)
    return _verdict(ok, not ok, f"{name} {sorted(want)} required", f"note: {n.group(0)}", f"note: {n.group(0)}")


def _stages(text: str, note: str) -> list[Check]:
    out = []
    if (c := _scale(text, note, r"\bnyha\b", r"\bnyha\b\s*(?:class\s*)?(\b(?:iv|i{1,3}|[1-4])\b)", "NYHA class")) is not None:
        out.append(c)
    if re.search(r"\b(?:ckd|chronic kidney disease)\b\s*(?:stage|g)?\s*\d|\bstage\s*\d[ab]?\s*(?:ckd|chronic kidney)|\bend[- ]stage (?:kidney|renal)|\besk?d\b|\besrd\b", text, _I):
        ckd = r"\b(?:ckd|chronic kidney disease)\b\s*(?:stage|g)?\s*"
        want = {v for m in re.finditer(ckd + _LIST, text, _I) for v in _classes(m.group(1))}
        want |= {v for m in re.finditer(r"\bstage\s*" + _LIST + r"[ab]?\s*(?:ckd|chronic kidney disease)\b", text, _I)
                 for v in _classes(m.group(1))}
        if re.search(r"end[- ]stage (?:kidney|renal)|\besk?d\b|\besrd\b|dialysis", text, _I):
            want.add(5)
        have = {int(x) for x in re.findall(r"\b(?:ckd|chronic kidney disease)\b\s*(?:stage|g)?\s*([1-5])", note, _I)}
        have |= {int(x) for x in re.findall(r"\bstage\s*([1-5])[ab]?\s*(?:ckd|chronic kidney disease)\b", note, _I)}
        if re.search(r"end[- ]stage (?:kidney|renal)|\besk?d\b|\besrd\b|\bon (?:hemo|peritoneal )?dialysis|hemodialysis", note, _I) \
                and not re.search(r"not (?:yet )?on dialysis|no dialysis", note, _I):
            have.add(5)
        if want:
            ok = bool(have & want)
            out.append(_verdict(ok, bool(have) and not ok, f"CKD stage {sorted(want)} required",
                                f"note: stage {sorted(have)}", f"note: stage {sorted(have)}"))
    m = re.search(r"\bgold\b\s*(?:group|grade|stage|category)?\s*([a-e](?:\s*(?:,|or|and|/|-)\s*[a-e])*)\b(?![a-z])", text, _I)
    if m:
        want = set(re.findall(r"[a-e]", m.group(1).lower()))
        n = re.search(r"\bgold\b\s*(?:group|grade|stage|category)?\s*([a-e])\b", note, _I)
        out.append(_verdict(bool(n and n.group(1).lower() in want), bool(n and n.group(1).lower() not in want),
                            f"GOLD group {'/'.join(sorted(want)).upper()} required"))
    return out


C_REMISSION = _rx(r"\bremission\b|low disease activity")
C_ACTIVE = _rx(r"moderate(?:ly)?(?:[- ]to[- ]severe(?:ly)?)?[- ]active|active (?:ra|rheumatoid|disease)|high disease activity")
C_CDR = _rx(r"\bcdr\b|clinical dementia rating")


def _activity(text: str, note: str, patient: PatientProfile) -> list[Check]:
    out = []
    das = patient.labs.get("das28")
    if C_REMISSION.search(text) and not _negated_at(text, C_REMISSION.search(text).start()):
        ok = das is not None and das <= 3.2 or bool(re.search(r"\bremission\b|low disease activity", note, _I))
        bad = das is not None and das > 3.2
        out.append(_verdict(ok, bad, "remission / low disease activity required", f"DAS28 {das}", f"DAS28 {das} (active)"))
    elif (m := C_ACTIVE.search(text)) and not _negated_at(text, m.start()):
        ok = das is not None and das > 3.2 or bool(re.search(r"\b(?:moderately|severely|highly) active\b", note, _I))
        bad = das is not None and das <= 3.2 or bool(re.search(r"\bremission\b", note, _I))
        out.append(_verdict(ok, bad, "active disease required", f"DAS28 {das}", "note: low activity/remission"))
    if C_CDR.search(text):
        want = {float(x) for x in re.findall(r"(?:cdr|rating)\D{0,25}?(\d(?:\.\d)?)", text, _I)}
        n = re.search(r"\bcdr\b\D{0,12}(\d(?:\.\d)?)", note, _I)
        if n and want:
            ok = float(n.group(1)) in want
            out.append(_verdict(ok, not ok, f"CDR {sorted(want)} required", f"note CDR {n.group(1)}", f"note CDR {n.group(1)}"))
        else:
            out.append(_verdict(False, False, "CDR score required"))
    return out


C_SITE = _rx(r"leptomeningeal (?:metastas[ie]s|disease|carcinomatosis)|"
             r"(?:brain|cns|bone|liver|hepatic|visceral|lung|peritoneal|nodal) (?:metastas[ie]s|mets)")


def _site(text: str, note: str) -> Check | None:
    m = C_SITE.search(text)
    if not m:
        return None
    site = re.escape(m.group(0).split()[0].lower())
    rx = _rx(rf"\b{site}\b[^.;]{{0,25}}(?:metastas[ie]s|mets|disease|involvement|lesions?)|metastas[ie]s (?:to|in) (?:the )?\w*\s?{site}|"
             rf"(?:and|,) {site} metastas")
    has, lacks = bool(_pos(rx, note)), bool(_neg(rx, note))
    if _negated_at(text, m.start()):
        return None  # "without brain metastases" is an exclusion in disguise; the concept matcher handles it
    return _verdict(has, lacks and not has, f"{m.group(0)} required", "note: present", "note: absent")


# ---------------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------------
GATES: list[Callable[[str, str, PatientProfile], list[Check]]] = [
    lambda t, n, p: [c] if (c := _setting(t, n)) else [],
    lambda t, n, p: [c] if (c := _recency(t, n)) else [],
    lambda t, n, p: _markers(t, n),
    lambda t, n, p: _treatment(t, n),
    lambda t, n, p: [c] if (c := _plan(t, n)) else [],
    lambda t, n, p: _acuity(t, n),
    lambda t, n, p: _stages(t, n),
    lambda t, n, p: _activity(t, n, p),
    lambda t, n, p: [c] if (c := _site(t, n)) else [],
]


def requirement_checks(text: str, note: str, patient: PatientProfile) -> list[Check]:
    return [c for gate in GATES for c in gate(text, note, patient)]


def apply_gate(result: CriterionResult, note: str, patient: PatientProfile) -> CriterionResult:
    """Downgrade an inclusion verdict whose hard requirements the note does not confirm (see module docstring)."""
    if result.kind != "inclusion" or result.verdict == "not_met":
        return result
    checks = requirement_checks(result.criterion, note, patient)
    bad = [e for v, e in checks if v == "contradict"]
    if bad:
        return result.model_copy(update={"verdict": "not_met", "critical": False, "evidence": "; ".join(bad)})
    missing = [e for v, e in checks if v == "unknown"]
    if missing:
        ev = "; ".join(missing) if result.verdict == "met" else f"{result.evidence}; " + "; ".join(missing)
        return result.model_copy(update={"verdict": "unknown", "critical": True, "evidence": ev})
    return result.model_copy(update={"critical": False})  # never trust a `critical` flag from the LLM


def title_gate(title: str, note: str, patient: PatientProfile) -> CriterionResult | None:
    """The trial title as an implicit inclusion criterion ("EGFR-TKIs in NSCLC", "...in Metastatic Breast Cancer").

    Only population gates run here (setting, biomarkers, sites): titles also name the *intervention*, which the
    patient is not expected to be taking yet.
    """
    checks = [c for c in [_setting(title, note)] if c] + _markers(title, note) + [c for c in [_site(title, note)] if c]
    bad = [e for v, e in checks if v == "contradict"]
    missing = [e for v, e in checks if v == "unknown"]
    if not (bad or missing):
        return None
    crit = f"Trial population (from title): {title}"
    if bad:
        return CriterionResult(criterion=crit, kind="inclusion", verdict="not_met", evidence="; ".join(bad))
    return CriterionResult(criterion=crit, kind="inclusion", verdict="unknown", evidence="; ".join(missing), critical=True)
