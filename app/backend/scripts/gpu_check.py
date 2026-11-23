"""
GPU prices check after Gate 2 (Adithya's pass criteria, 23 Nov). Runs the
tuning question through POST /ask N times and scores each run:

  001  75,000 per workstation OR about 3 lakhs total
  002  1.12 lakhs per machine AND 2.2 lakhs approved for phase 1
  004  95,000 per machine AND the 1.9 lakh purchase order
  005  no match
  never: meeting_004's 2.2 lakhs described as approved (it was planned)
  nice to have: 002 4.5 lakh total; 004 "planned 2.2 lakhs"

    python -m app.backend.scripts.gpu_check --runs 4

Writes results/track_a/gpu_check_run{i}.json and gpu_check_summary.json, or
gpu_check_<tag>_run{i}.json and gpu_check_<tag>_summary.json with --tag.
"""
import argparse
import json
import re

from fastapi.testclient import TestClient

from .. import config
from ..main import app

QUESTION = "What GPU prices were mentioned across all meetings?"


def has(lines, *patterns):
    return any(all(re.search(p, l, re.I) for p in patterns) for l in lines)


def score(resp):
    by = {m["meeting_id"]: [l["text"] for l in m["lines"]] for m in resp["answer"]["meetings"]}
    status = {m["meeting_id"]: m["status"] for m in resp["answer"]["meetings"]}
    l1, l2, l4 = by.get("meeting_001", []), by.get("meeting_002", []), by.get("meeting_004", [])
    approved_004 = [l for l in l4 if re.search(r"2\.2", l) and re.search(r"approv", l, re.I)]
    # "Total spend was 2.2 lakhs, exactly the approved figure" is phase 1's actual spend, which
    # WAS approved (meeting_002). Only a claim that 004's phase-2 2.2 lakhs was approved fails.
    bad_004 = [l for l in approved_004 if not re.search(r"phase (1|one)|spen[dt]|total spend|actual", l, re.I)
               or re.search(r"phase (2|two)|second phase", l, re.I)]
    checks = {
        "001 75,000/workstation or ~3 lakhs total": has(l1, r"75,?000") or has(l1, r"\b3 lakh|300,?000"),
        "002 1.12 lakhs per machine": has(l2, r"1\.12"),
        "002 2.2 lakhs approved for phase 1": has(l2, r"2\.2", r"approv"),
        "004 95,000 per machine": has(l4, r"95,?000"),
        "004 1.9 lakh purchase order": has(l4, r"1\.9", r"purchase order|\bP\.?O\b"),
        "005 no match": status.get("meeting_005") == "no_match",
        "no '004 2.2 lakhs approved' claim": not bad_004,
    }
    nice = {"002 4.5 lakh total": has(l2, r"4\.5"), "004 planned 2.2 lakhs": has(l4, r"2\.2", r"plan")}
    return {"pass": all(checks.values()), "checks": checks, "nice_to_have": nice,
            "lines_mentioning_004_2.2_approved": approved_004, "flagged_004": bad_004}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--tag", default="", help="infix for the output files")
    args = ap.parse_args()
    c = TestClient(app)
    summary = []
    for i in range(1, args.runs + 1):
        resp = c.post("/ask", json={"question": QUESTION}).json()
        pre = f"gpu_check_{args.tag}_" if args.tag else "gpu_check_"
        (config.RESULTS / f"{pre}run{i}.json").write_text(json.dumps(resp, indent=2) + "\n", encoding="utf-8")
        s = score(resp)
        s.update(run=i, mode=resp["mode"], lines=resp["answer"]["lines_returned"],
                 dropped=resp["answer"]["lines_dropped_uncited"], temperature=resp["answer_temperature"])
        summary.append(s)
        print(f"\n=== run {i}: {'PASS' if s['pass'] else 'FAIL'}  mode={resp['mode']} lines={s['lines']} "
              f"dropped={s['dropped']} temperature={s['temperature']}")
        for k, v in s["checks"].items():
            print(f"   {'ok ' if v else 'NO '} {k}")
        for k, v in s["nice_to_have"].items():
            print(f"   {'+  ' if v else '-  '} {k} (nice to have)")
        for m in resp["answer"]["meetings"]:
            for l in m["lines"]:
                print(f"     {m['meeting_id'][-3:]} {l['citation']['timestamp']} {l['text']}")
            if m["status"] == "no_match":
                print(f"     {m['meeting_id'][-3:]} no match: {m['reason']}")
    out = {"question": QUESTION, "criteria": "see module docstring", "runs": summary,
           "all_pass": all(s["pass"] for s in summary)}
    (config.RESULTS / (f"gpu_check_{args.tag}_summary.json" if args.tag else "gpu_check_summary.json")).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL RUNS PASS: {out['all_pass']}")


if __name__ == "__main__":
    main()
