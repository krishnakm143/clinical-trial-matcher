"""`trialmatch match "<note>"` | `trialmatch eval` | `trialmatch serve`"""
from __future__ import annotations

import argparse
import json

ICON = {"eligible": "[ELIGIBLE]", "likely_eligible": "[LIKELY]", "needs_review": "[REVIEW]", "ineligible": "[NO]"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trialmatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match", help="match a clinical note against the trial registry")
    m.add_argument("note")
    m.add_argument("-k", type=int, default=5)
    m.add_argument("--json", action="store_true")
    sub.add_parser("eval", help="run the offline evaluation")
    s = sub.add_parser("serve", help="start the API")
    s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    if args.cmd == "match":
        from .matcher import TrialMatcher

        patient, matches = TrialMatcher().match(args.note, k=args.k)
        if args.json:
            print(json.dumps({"patient": patient.model_dump(), "matches": [x.model_dump() for x in matches]}, indent=2))
            return
        print(f"Patient: age={patient.age} sex={patient.sex} conditions={patient.conditions} labs={patient.labs}\n")
        for x in matches:
            print(f"{ICON[x.status]:<11} {x.trial_id}  score={x.score:.2f}  {x.title}")
            for r in x.reasons[:4]:
                print(f"            - {r}")
    elif args.cmd == "eval":
        from .evaluate import main as run

        run()
    else:
        import uvicorn

        uvicorn.run("trialmatch.api:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
