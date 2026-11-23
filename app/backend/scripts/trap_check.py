"""
Absent-subject checks for the rule-3 port (Gate 3): each question is about
something no meeting discusses, so every meeting must come back "no match"
and no line may be returned.

  cafeteria   the demo trap (also the contaminated held-out H19)
  T5, T6      tuning checks (tuning_questions.json), not in the held-out set

    python -m app.backend.scripts.trap_check

Writes results/track_a/trap_check.json, or trap_check_<tag>.json with --tag.
trap_check.json is the run with rule 7 (the ported query.py rule 3) alone.
"""
import argparse
import json

from fastapi.testclient import TestClient

from .. import config
from ..main import app

QUESTIONS = [
    ("cafeteria", "How much was approved for the cafeteria renovation?"),
    ("T5", "How much will the new library cost?"),
    ("T6", "Who is in charge of the annual sports day?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="suffix for the output file")
    args = ap.parse_args()
    c = TestClient(app)
    out, ok_all = [], True
    for qid, q in QUESTIONS:
        r = c.post("/ask", json={"question": q}).json()
        lines = [(m["meeting_id"], l["text"]) for m in r["answer"]["meetings"] for l in m["lines"]]
        ok = not lines and len(r["answer"]["no_match"]) == len(r["meetings_in_scope"])
        ok_all &= ok
        out.append({"id": qid, "question": q, "pass": ok, "response": r})
        print(f"\n{qid}: {'PASS' if ok else 'FAIL'}  mode={r['mode']} rows={r['cypher']['row_count'] if r['cypher'] else None} "
              f"lines={len(lines)} no_match={len(r['answer']['no_match'])}/{len(r['meetings_in_scope'])}")
        for m in r["answer"]["meetings"]:
            print(f"   {m['meeting_id'][-3:]} [{m['mode']}] {m['status']}: "
                  + ("; ".join(l["text"] for l in m["lines"]) or m["reason"]))
    name = f"trap_check_{args.tag}.json" if args.tag else "trap_check.json"
    (config.RESULTS / name).write_text(
        json.dumps({"all_pass": ok_all, "checks": out}, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL ABSENT-SUBJECT CHECKS PASS: {ok_all}")


if __name__ == "__main__":
    main()
