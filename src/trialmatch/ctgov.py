"""ClinicalTrials.gov API v2 client, eligibility-text parser and corpus I/O.

Three pieces live here:

* `CTGovClient`: a small stdlib-only HTTP client for https://clinicaltrials.gov/api/v2 with retries
  (exponential backoff, honours `Retry-After`), an on-disk response cache and record/replay fixtures, so
  tests run fully offline against real recorded responses.
* `split_eligibility`: turns the free-text `eligibilityCriteria` block into inclusion / exclusion lists.
  Real registry text is messy: `Inclusion Criteria:` headers (also `Key Inclusion Criteria`, `INCLUSION:`,
  "Participants are eligible ... if:" sentences, headers buried inside a numbered list), `*`/`-`/`•`
  bullets, `1.`/`a)`/`(i)` numbering, nested lists, and markdown escapes such as `\\<`.
* `study_to_trial` + `save_corpus`/`load_corpus`: map an API study to the `Trial` model and persist the
  corpus as compact gzipped JSON lines.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from .models import Trial

log = logging.getLogger(__name__)

BASE_URL = "https://clinicaltrials.gov/api/v2"
DEFAULT_STATUSES = ("RECRUITING",)
ACTIVE_STATUSES = frozenset({"RECRUITING", "ACTIVE_NOT_RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"})
FIELDS = (
    "NCTId", "BriefTitle", "Condition", "Keyword", "Phase", "StudyType", "OverallStatus", "BriefSummary",
    "EligibilityModule", "LocationCity", "LocationCountry",
)
Mode = Literal["live", "record", "replay"]


class ReplayMiss(LookupError):
    """Raised in replay mode when a request has no recorded fixture."""


class CTGovClient:
    """ClinicalTrials.gov v2 client.

    mode="live"   network, read/write `cache_dir` if given (re-runs of an ingest are free)
    mode="record" network, always (re)write the response to `fixtures_dir`
    mode="replay" never touches the network; serves responses from `fixtures_dir` or raises `ReplayMiss`
    """

    def __init__(self, mode: Mode = "live", cache_dir: str | Path | None = None, fixtures_dir: str | Path | None = None,
                 base_url: str = BASE_URL, max_retries: int = 4, backoff: float = 1.0, timeout: float = 30.0,
                 min_interval: float = 0.25):
        if mode in ("record", "replay") and fixtures_dir is None:
            raise ValueError(f"mode={mode!r} needs fixtures_dir")
        self.mode, self.base_url = mode, base_url.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.fixtures_dir = Path(fixtures_dir) if fixtures_dir else None
        self.max_retries, self.backoff, self.timeout, self.min_interval = max_retries, backoff, timeout, min_interval
        self.requests_made = 0
        self._last = 0.0

    # -- transport -------------------------------------------------------------------------------
    @staticmethod
    def request_key(path: str, params: dict) -> str:
        canon = json.dumps({"path": path, "params": {k: params[k] for k in sorted(params)}}, sort_keys=True)
        return hashlib.sha1(canon.encode()).hexdigest()[:16]

    def get(self, path: str, params: dict | None = None) -> dict:
        params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        key = self.request_key(path, params)
        if self.mode == "replay":
            fx = self.fixtures_dir / f"{key}.json"
            if not fx.exists():
                raise ReplayMiss(f"no fixture for {path} {params} (key {key})")
            return json.loads(fx.read_text())["response"]
        cached = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if self.mode == "live" and cached and cached.exists():
            return json.loads(cached.read_text())["response"]
        data = self._fetch(path, params)
        record = {"path": path, "params": params, "response": data}
        targets = [self.fixtures_dir / f"{key}.json"] if self.mode == "record" else []
        if cached:
            targets.append(cached)
        for t in targets:
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(json.dumps(record, ensure_ascii=False))
        return data

    def _fetch(self, path: str, params: dict) -> dict:
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "trialmatch/0.2"})
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                self.requests_made += 1
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if not retryable or attempt == self.max_retries:
                    raise
                delay = _retry_after(exc) or self.backoff * 2**attempt
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.max_retries:
                    raise
                delay = self.backoff * 2**attempt
                log.debug("network error %s", exc)
            delay += random.uniform(0, 0.25 * delay)
            log.warning("ClinicalTrials.gov request failed (attempt %d); retrying in %.1fs", attempt + 1, delay)
            time.sleep(delay)
        raise RuntimeError("unreachable")

    # -- endpoints -------------------------------------------------------------------------------
    def iter_studies(self, condition: str, statuses: tuple[str, ...] = DEFAULT_STATUSES, page_size: int = 50,
                     max_studies: int | None = None, fields: tuple[str, ...] = FIELDS) -> Iterator[dict]:
        """Yield raw study records for a condition search, following `nextPageToken`."""
        token, seen = None, 0
        while True:
            size = page_size if max_studies is None else min(page_size, max_studies - seen)
            data = self.get("studies", {
                "query.cond": condition, "filter.overallStatus": ",".join(statuses), "pageSize": size,
                "fields": ",".join(fields), "format": "json", "pageToken": token,
            })
            for study in data.get("studies", []):
                yield study
                seen += 1
                if max_studies is not None and seen >= max_studies:
                    return
            token = data.get("nextPageToken")
            if not token:
                return

    def search(self, condition: str, statuses: tuple[str, ...] = DEFAULT_STATUSES, page_size: int = 50,
               max_studies: int | None = 60) -> list[Trial]:
        """Search a condition and return parsed `Trial`s (studies without criteria text are skipped)."""
        out = []
        for study in self.iter_studies(condition, statuses, page_size, max_studies):
            trial = study_to_trial(study, query_condition=condition)
            if trial is not None:
                out.append(trial)
        return out

    def get_study(self, nct_id: str) -> Trial | None:
        data = self.get(f"studies/{nct_id}", {"fields": ",".join(FIELDS), "format": "json"})
        return study_to_trial(data)


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    try:
        return float(exc.headers.get("Retry-After"))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------------
# Age / sex
# ---------------------------------------------------------------------------------------------------
_AGE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(year|month|week|day|hour|minute)s?\s*$", re.I)
_UNIT_YEARS = {"year": 1.0, "month": 1 / 12, "week": 1 / 52.1775, "day": 1 / 365.25, "hour": 1 / 8766, "minute": 1 / 525960}
MAX_AGE_DEFAULT = 120


def parse_age(value: str | None, default: int) -> int:
    """'18 Years' -> 18, '6 Months' -> 0, 'N/A' / None -> default. Always floors to whole years."""
    if value is None:
        return default
    m = _AGE.match(str(value))
    if not m:
        return default
    return int(float(m.group(1)) * _UNIT_YEARS[m.group(2).lower()] + 1e-9)


def parse_sex(value: str | None) -> str:
    v = (value or "ALL").strip().lower()
    return v if v in {"female", "male"} else "all"


# ---------------------------------------------------------------------------------------------------
# Eligibility text -> inclusion / exclusion lists
# ---------------------------------------------------------------------------------------------------
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!<>~|=^])")
_BULLET = re.compile(
    r"^(?P<indent>\s*)(?P<marker>[*\-+•·▪◦●○■□➢►–—]|o(?=\s)|\(?\d{1,3}[.)](?!\d)|\(\d{1,3}\)|\(?[a-zA-Z][.)](?=\s)"
    r"|\([a-zA-Z]\)|\(?[ivxIVX]{1,5}[.)](?=\s)|\([ivxIVX]{1,5}\))\s*"
)
_HDR_PREFIX_BLOCK = {"meet", "meets", "met", "meeting", "all", "the", "any", "other", "these", "those", "fulfil",
                     "fulfill", "fulfills", "fulfils", "satisfy", "satisfies", "see", "per", "of", "above", "following",
                     "no", "not", "without", "and", "or", "with", "to", "who", "has", "have", "must", "may", "remaining"}
_HDR = re.compile(r"^(?P<prefix>(?:[\w\-/()]+\s+){0,4}?)(?P<kind>inclusion|exclusion|eligibility|ineligibility)\s+criteri(?:a|on)s?\b"
                  r"(?P<tail>.*)$", re.I)
_HDR_SHORT = re.compile(r"^(?:key\s+)?(?P<kind>inclusions?|exclusions?)\s*[:\-–]?\s*$", re.I)
_SENT_EXC = re.compile(r"\b(excluded|exclusion|not be eligible|ineligible|not be (?:included|enrolled)|not eligible)\b", re.I)
_SENT_INC = re.compile(r"\b(eligible|included|inclusion|enrol+ed|participate)\b", re.I)
_SENT_CUE = re.compile(r"\b(following|only if|if (?:they|the|he|she|all|any)|must|criteria)\b|\bif\s*:$", re.I)
_SENT_OTHER = re.compile(r"\b(withdrawn|withdrawal|discontinu\w*|removed from the study|stopping rules?)\b", re.I)
_INLINE_ENUM = re.compile(r"(?:^|(?<=[\s;,.]))\(?(\d{1,2})[.)]\s+")
_EXCEPTION_LEAD = re.compile(r"\b(may be (?:enrolled|included|eligible)|are (?:eligible|allowed|permitted)|is (?:allowed|permitted)|"
                             r"except|unless|exception|with the exception|will not be excluded|can be enrolled)\b", re.I)
_TRAILING_HDR = re.compile(r"\s(?:key\s+)?(?:inclusion|exclusion)\s+criteria\s*:?\s*$", re.I)
_MIDLINE_HDR = re.compile(r"(?<=[.;)])\s+(?:key\s+)?(?:inclusion|exclusion)\s+criteria\s*:", re.I)
_OR_GROUP = re.compile(r"\b(?:one|any|either|1)\b[^:]{0,40}\b(?:following|criteria|below)\b|\bor\b\s*:?$", re.I)


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")


def redact(text: str) -> str:
    """Registry text occasionally embeds a contact mailbox or phone number; never store them."""
    return _PHONE.sub("[phone removed]", _EMAIL.sub("[email removed]", text))


def _clean(text: str) -> str:
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" ;,").removesuffix(" and").removesuffix(" or").removesuffix(";").strip()


def _header(text: str, sentences: bool = True) -> str | None:
    """Return 'inclusion' / 'exclusion' / 'neutral' / 'other' if the line is a section header, else None.

    `sentences` also accepts lead-in sentences ("Participants are eligible ... only if:"); it is off for
    bulleted lines, where such sentences are usually a criterion with sub-items, not a section switch."""
    s = re.sub(r"^[#>\s]+", "", text).strip().strip("*_").strip()
    s = re.sub(r"^(?:\d+(?:\.\d+)+\.?|[IVX]+\.)\s+", "", s)  # "8.2 Exclusion Criteria", "II. Inclusion"
    if not s or (len(s) > 160 and not re.match(r"^(?:key\s+)?(?:inclusion|exclusion)\s+criteria\s*:", s, re.I)):
        return None
    if re.fullmatch(r"(?:withdrawal|discontinuation|removal)\s+criteria\s*:?", s, re.I):
        return "other"
    if s.isupper() and len(s) < 60 and not re.search(r"\d|[.;]$", s) and len(s.split()) >= 2:
        return "neutral"  # e.g. "PRIOR TO STEP 1 REGISTRATION"
    if m := _HDR_SHORT.match(s):
        return "inclusion" if m.group("kind").lower().startswith("inc") else "exclusion"
    m = _HDR.match(s)
    if m and (len(s) <= 110 or m.group("tail").lstrip().startswith(":")):
        prefix = m.group("prefix").lower().split()
        tail = m.group("tail").split(":", 1)[0]
        if not any(w.strip("()") in _HDR_PREFIX_BLOCK for w in prefix) and len(tail) <= 70 and not re.search(
            r"\b(are|is|were|was)\s+(met|not|fulfilled|satisfied)\b", tail, re.I
        ):
            kind = m.group("kind").lower()
            return {"inclusion": "inclusion", "exclusion": "exclusion", "ineligibility": "exclusion"}.get(kind, "neutral")
    if re.match(r"^(?:withdrawal|discontinuation|removal)\s+criteria\b", s, re.I):
        return "other"
    if sentences and s.endswith(":") and len(s) < 220 and _SENT_CUE.search(s):
        if _SENT_OTHER.search(s):
            return "other"
        if _SENT_EXC.search(s):
            return "exclusion"
        if _SENT_INC.search(s):
            return "inclusion"
    return None


def _header_remainder(text: str) -> str:
    """'Inclusion Criteria: adults with T2D' -> 'adults with T2D' (empty when the header stands alone)."""
    s = text.strip()
    m = _HDR.match(re.sub(r"^[#>\s*]+", "", s))
    if m and ":" in m.group("tail"):
        return m.group("tail").split(":", 1)[1].strip()
    return ""


class _Item:
    __slots__ = ("text", "indent", "children")

    def __init__(self, text: str, indent: int):
        self.text, self.indent, self.children = text, indent, []


def _flatten(item: _Item, section: str) -> list[str]:
    text = _clean(item.text)
    if not item.children:
        return [_clean(p) for p in _split_run_on(text) if _keep(p)]
    kids = [k for c in item.children for k in _flatten(c, section)]
    if not kids:
        return [text] if _keep(text) else []
    if not text.endswith(":"):
        # A bullet with indented sub-bullets but no lead-in colon: the children qualify the parent.
        return [f"{text}; " + "; ".join(kids)]
    lead = text.rstrip(":").strip()
    if section == "inclusion" and _OR_GROUP.search(text):
        return [f"{lead}: " + " OR ".join(kids)]  # disjunctive inclusion -> keep as one criterion
    if len(lead) > 140 or _EXCEPTION_LEAD.search(lead):
        # long lead-ins and "... the following are allowed:" lists only make sense as one unit
        return [f"{lead}: " + "; ".join(kids)]
    return [f"{lead}: {k}" for k in kids]


_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}
_INLINE_ROMAN = re.compile(r"(?:^|(?<=[\s;,.]))\(?(i{1,3}|iv|vi{0,3}|ix|x)\)\s+")


def _enum_run(text: str, rx: re.Pattern, value) -> list[str] | None:
    marks = list(rx.finditer(text))
    run = marks[:1]
    for m in marks[1:]:  # longest run of consecutive numbers starting at the first marker
        if value(m.group(1)) == value(run[-1].group(1)) + 1:
            run.append(m)
    leading = bool(run) and run[0].start() <= 3
    continued = bool(run) and value(run[0].group(1)) == 2  # the "1." / "i)" was already consumed as the bullet marker
    if (leading or continued) and len(run) >= 2:
        bounds = ([] if leading else [0]) + [m.start() for m in run] + [len(text)]
        parts = [text[a:b] for a, b in zip(bounds, bounds[1:], strict=False)]
        return [rx.sub("", p, count=1).strip(" ;,") if rx.match(p) else p.strip(" ;,") for p in parts]
    return None


def _split_run_on(text: str) -> list[str]:
    """Split one-paragraph lists: '1) Aged 18+; 2) Breast cancer; 3) ...', 'i) ... ii) ...' or 'A, B, C' run-ons."""
    for rx, value in ((_INLINE_ENUM, int), (_INLINE_ROMAN, lambda r: _ROMAN[r.lower()])):
        parts = _enum_run(text, rx, value)
        if parts:
            return [q for p in parts for q in _split_run_on(p)] if rx is _INLINE_ENUM else parts
    if len(text) > 200:
        parts = re.split(r",\s+(?=[A-Z][a-z])", text)
        if len(parts) >= 4 and sum(map(len, parts)) / len(parts) > 15:
            return [p.strip(" ;,") for p in parts]
    return [text]


def _keep(text: str) -> bool:
    t = text.strip(" .:;-")
    return len(t) >= 3 and bool(re.search(r"[A-Za-z]{2}", t)) and _header(text, sentences=False) is None


def split_eligibility(text: str | None) -> tuple[list[str], list[str]]:
    """Split a ClinicalTrials.gov `eligibilityCriteria` block into (inclusion, exclusion) criteria."""
    if not text:
        return [], []
    text = _MD_ESCAPE.sub(r"\1", redact(text).replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    "))
    for bad, good in (("\u00a0", " "), ("\u200b", ""), ("\uff1a", ":"), ("\u2009", " ")):
        text = text.replace(bad, good)
    sections: dict[str, list[_Item]] = {"preamble": [], "inclusion": [], "exclusion": [], "other": []}
    current, saw_header = "preamble", False
    stack: list[_Item] = []

    lines = []
    for raw in text.split("\n"):  # "Able to give informed consent Exclusion criteria" -> item + header
        mid = _MIDLINE_HDR.search(raw)
        if mid and raw[: mid.start()].strip() and not re.search(r"\b(the|other|all|any|of|these|per|no)\s*$", raw[: mid.start()], re.I):
            lines += [raw[: mid.start()], raw[mid.start():].strip()]
            continue
        m = _TRAILING_HDR.search(raw)
        if m and m.start() > 0 and raw[: m.start()].strip() and not re.search(r"\b(the|other|all|any|of|these|per)\s*$", raw[: m.start()], re.I):
            prefix = raw[: m.start()]
            # "Control group Inclusion criteria": a short cohort label, not a criterion
            lines += ([] if len(_BULLET.sub("", prefix).split()) <= 3 else [prefix]) + [m.group(0).strip()]
        else:
            lines.append(raw)

    for raw in lines:
        if not raw.strip():
            continue
        bm = _BULLET.match(raw)
        kind = _header(raw, sentences=bm is None and not raw.startswith(" "))
        if kind is None and bm:
            kind = _header(raw[bm.end():], sentences=False)  # "* Inclusion Criteria:" / "10. Exclusion Criteria:"
        if kind is not None:
            if kind != "neutral":
                current, saw_header = kind, saw_header or kind != "other"
            stack = []
            rest = _header_remainder(raw)
            if rest and kind in ("inclusion", "exclusion"):
                item = _Item(rest, 0)
                sections[current].append(item)
                stack = [item]
            continue
        bm = _BULLET.match(raw)
        if bm:
            indent = len(bm.group("indent").expandtabs(4)) + 1  # bullets nest one level deeper than plain text
            body = raw[bm.end():]
        else:
            indent = len(raw) - len(raw.lstrip(" "))
            body = raw
        if not body.strip():
            continue
        item = _Item(body, indent)
        while stack and stack[-1].indent >= indent:
            stack.pop()
        parent = stack[-1] if stack else None
        if parent is not None and indent > parent.indent and (parent.text.rstrip().endswith(":") or indent - parent.indent >= 2):
            parent.children.append(item)
        else:
            sections[current].append(item)
        stack.append(item)

    inc = [c for it in sections["inclusion"] for c in _flatten(it, "inclusion")]
    exc = [c for it in sections["exclusion"] for c in _flatten(it, "exclusion")]
    pre = [c for it in sections["preamble"] for c in _flatten(it, "inclusion")]
    if not saw_header or not sections["inclusion"]:
        inc = pre + inc  # no (inclusion) header at all: treat leading free text as inclusion
    return _dedupe(inc), _dedupe(exc)


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = it.lower()
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


# ---------------------------------------------------------------------------------------------------
# Study -> Trial, corpus I/O
# ---------------------------------------------------------------------------------------------------
def _locations(module: dict, limit: int = 8) -> list[str]:
    out = []
    for loc in module.get("locations", []) or []:
        label = ", ".join(x for x in (loc.get("city"), loc.get("country")) if x)
        if label and label not in out:
            out.append(label)
    return out[:limit]


def study_to_trial(study: dict, query_condition: str | None = None, summary_chars: int = 600) -> Trial | None:
    """Map one API v2 study record to a `Trial`. Returns None when it has no usable eligibility text."""
    ps = study.get("protocolSection", study)
    ident, status = ps.get("identificationModule", {}), ps.get("statusModule", {})
    elig = ps.get("eligibilityModule", {})
    inclusion, exclusion = split_eligibility(elig.get("eligibilityCriteria"))
    if not inclusion and not exclusion:
        return None
    conditions = ps.get("conditionsModule", {}).get("conditions", []) or []
    keywords = ps.get("conditionsModule", {}).get("keywords", []) or []
    phases = [p for p in ps.get("designModule", {}).get("phases", []) or [] if p != "NA"]
    summary = redact(re.sub(r"\s+", " ", ps.get("descriptionModule", {}).get("briefSummary", "") or "").strip())
    if len(summary) > summary_chars:
        summary = summary[:summary_chars].rsplit(" ", 1)[0] + " ..."
    locs = ps.get("contactsLocationsModule", {})
    return Trial(
        id=ident["nctId"],
        title=ident.get("briefTitle", ident["nctId"]),
        condition=(query_condition or (conditions[0] if conditions else "")).lower(),
        phase="/".join(p.replace("PHASE", "Phase ").replace("EARLY_", "Early ") for p in phases) or "N/A",
        min_age=parse_age(elig.get("minimumAge"), 0),
        max_age=parse_age(elig.get("maximumAge"), MAX_AGE_DEFAULT),
        sex=parse_sex(elig.get("sex")),
        summary=summary,
        inclusion=inclusion,
        exclusion=exclusion,
        source="ctgov",
        status=status.get("overallStatus", "UNKNOWN"),
        conditions=conditions,
        keywords=keywords[:12],
        healthy_volunteers=bool(elig.get("healthyVolunteers", False)),
        locations=_locations(locs),
        n_locations=len(locs.get("locations", []) or []),
        query_conditions=[query_condition.lower()] if query_condition else [],
    )


def save_corpus(trials: list[Trial], path: str | Path, meta: dict | None = None) -> Path:
    """Write the corpus as gzipped JSON lines; the first line is a `{"_meta": ...}` header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(json.dumps({"_meta": meta or {}}, ensure_ascii=False, separators=(",", ":")) + "\n")
        for t in trials:
            fh.write(json.dumps(t.model_dump(exclude_defaults=True), ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


def load_corpus(path: str | Path) -> tuple[list[Trial], dict]:
    trials, meta = [], {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if "_meta" in row:
                meta = row["_meta"]
            else:
                trials.append(Trial.model_validate(row))
    return trials, meta


def ingest(client: CTGovClient, conditions: list[str], per_condition: int = 60,
           statuses: tuple[str, ...] = DEFAULT_STATUSES, page_size: int = 50) -> tuple[list[Trial], dict]:
    """Pull `per_condition` trials for each condition, de-duplicate across conditions, return (trials, meta)."""
    by_id: dict[str, Trial] = {}
    counts: dict[str, int] = {}
    skipped = 0
    for cond in conditions:
        cond = cond.strip().lower()
        if not cond:
            continue
        new = 0
        for study in client.iter_studies(cond, statuses, page_size=page_size, max_studies=per_condition):
            trial = study_to_trial(study, query_condition=cond)
            if trial is None:
                skipped += 1
                continue
            if trial.id in by_id:
                if cond not in by_id[trial.id].query_conditions:
                    by_id[trial.id].query_conditions.append(cond)
                continue
            by_id[trial.id] = trial
            new += 1
        counts[cond] = new
        log.info("%s: %d new trials", cond, new)
    trials = list(by_id.values())
    try:
        version = client.get("version")
    except Exception:  # replay without a recorded /version, or a transient failure: metadata only
        version = {}
    meta = {
        "source": "ClinicalTrials.gov API v2",
        "base_url": client.base_url,
        "api_version": version.get("apiVersion"),
        "api_data_timestamp": version.get("dataTimestamp"),
        "snapshot_date": time.strftime("%Y-%m-%d"),
        "statuses": list(statuses),
        "per_condition": per_condition,
        "conditions": counts,
        "n_trials": len(trials),
        "skipped_no_criteria": skipped,
        "n_inclusion": sum(len(t.inclusion) for t in trials),
        "n_exclusion": sum(len(t.exclusion) for t in trials),
    }
    return trials, meta
