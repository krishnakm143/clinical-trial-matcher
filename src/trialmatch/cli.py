"""trialmatch CLI.

  trialmatch ingest --conditions "type 2 diabetes,breast cancer" --per-condition 60   # ClinicalTrials.gov -> data/
  trialmatch index                                                                     # build + persist the index
  trialmatch match "<note>" [--corpus ctgov|teaching]
  trialmatch eval [--corpus all|teaching|ctgov|heldout]
  trialmatch pool                                                                      # candidate pools for labelling
  trialmatch serve
"""
from __future__ import annotations

import argparse
import json
import logging
import time

ICON = {"eligible": "[ELIGIBLE]", "likely_eligible": "[LIKELY]", "needs_review": "[REVIEW]", "ineligible": "[NO]"}
DEFAULT_CONDITIONS = ("type 2 diabetes,obesity,chronic kidney disease,heart failure,breast cancer,prostate cancer,"
                      "non-small cell lung cancer,asthma,copd,major depressive disorder,alzheimer disease,rheumatoid arthritis")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trialmatch")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="pull recruiting trials from ClinicalTrials.gov API v2")
    ing.add_argument("--conditions", default=DEFAULT_CONDITIONS, help="comma-separated condition queries")
    ing.add_argument("--per-condition", type=int, default=60)
    ing.add_argument("--status", default="RECRUITING", help="comma-separated overallStatus filter, e.g. RECRUITING,ACTIVE_NOT_RECRUITING")
    ing.add_argument("--page-size", type=int, default=50)
    ing.add_argument("--out", default=None, help="output .jsonl.gz (default data/ctgov_trials.jsonl.gz)")
    ing.add_argument("--cache-dir", default=None, help="HTTP response cache (default <TRIALMATCH_CACHE>/http)")
    mode = ing.add_mutually_exclusive_group()
    mode.add_argument("--record", metavar="DIR", help="save every response as a replay fixture in DIR")
    mode.add_argument("--replay", metavar="DIR", help="offline: serve responses from fixtures in DIR")

    idx = sub.add_parser("index", help="build and persist the retrieval index")
    idx.add_argument("--corpus", choices=["ctgov", "teaching"], default="ctgov")

    m = sub.add_parser("match", help="match a clinical note against a trial corpus")
    m.add_argument("note")
    m.add_argument("-k", type=int, default=5)
    m.add_argument("--corpus", choices=["ctgov", "teaching"], default="ctgov")
    m.add_argument("--candidates", type=int, default=None, help="retrieved trials to assess (default 25 on ctgov)")
    m.add_argument("--json", action="store_true")

    e = sub.add_parser("eval", help="run the offline evaluation")
    e.add_argument("--corpus", choices=["all", "teaching", "ctgov", "heldout"], default="all")
    e.add_argument("--out", default=None, help="write the metrics JSON here")

    pool = sub.add_parser("pool", help="write top-k pools (BM25 U dense U hybrid) for relevance labelling")
    pool.add_argument("--depth", type=int, default=15)
    pool.add_argument("--out", default=None)

    s = sub.add_parser("serve", help="start the API")
    s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.cmd == "ingest":
        _ingest(args)
    elif args.cmd == "index":
        from .matcher import TrialMatcher

        t0 = time.perf_counter()
        r = TrialMatcher(corpus=args.corpus, cache=True).retriever
        src = "loaded from cache" if r.loaded_from_cache else "built"
        print(f"{len(r.trials)} trials, dense={r.encoder.backend}, {src} in {time.perf_counter() - t0:.2f}s -> {r.index_path}")
    elif args.cmd == "match":
        from .matcher import TrialMatcher

        matcher = TrialMatcher(corpus=args.corpus)
        patient, matches = matcher.match(args.note, k=args.k, candidates=args.candidates)
        if args.json:
            print(json.dumps({"patient": patient.model_dump(), "matches": [x.model_dump() for x in matches]}, indent=2))
            return
        print(f"Patient: age={patient.age} sex={patient.sex} conditions={patient.conditions} labs={patient.labs}\n")
        for x in matches:
            print(f"{ICON[x.status]:<11} {x.trial_id}  score={x.score:.2f}  {x.title[:90]}")
            for r in x.reasons[:4]:
                print(f"            - {r[:160]}")
    elif args.cmd == "eval":
        from .evaluate import main as run

        run(corpus=args.corpus, out=args.out)
    elif args.cmd == "pool":
        from .evaluate import write_pools

        print(write_pools(depth=args.depth, out=args.out))
    else:
        import uvicorn

        uvicorn.run("trialmatch.api:app", host="0.0.0.0", port=args.port)


def _ingest(args: argparse.Namespace) -> None:
    from pathlib import Path

    from .ctgov import CTGovClient, ingest, save_corpus
    from .matcher import CTGOV_PATH
    from .retrieval import cache_dir

    if args.replay:
        client = CTGovClient(mode="replay", fixtures_dir=args.replay)
    elif args.record:
        client = CTGovClient(mode="record", fixtures_dir=args.record, cache_dir=args.cache_dir)
    else:
        client = CTGovClient(mode="live", cache_dir=args.cache_dir or cache_dir() / "http")
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    statuses = tuple(s.strip().upper() for s in args.status.split(",") if s.strip())
    trials, meta = ingest(client, conditions, per_condition=args.per_condition, statuses=statuses, page_size=args.page_size)
    out = save_corpus(trials, Path(args.out) if args.out else CTGOV_PATH, meta)
    print(json.dumps(meta["conditions"], indent=2))
    print(f"{meta['n_trials']} trials ({meta['n_inclusion']} inclusion / {meta['n_exclusion']} exclusion criteria), "
          f"{client.requests_made} HTTP requests -> {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
