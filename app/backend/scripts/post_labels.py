"""
Post filled rows of results/track_a/label_sheet.csv to the backend's
POST /labels (Gate 2 decision 6). Standard library only: runs with any
Python 3, as long as the backend is up.

    python app/backend/scripts/post_labels.py --dry-run          # validate only
    python app/backend/scripts/post_labels.py                    # post
    python app/backend/scripts/post_labels.py my_sheet.csv --annotator "Havya"

Fill in, per row:
  judgement   correct | wrong | unsure                 (blank rows are skipped)
  error_type  blank, or one of the ids from GET /labels/options, e.g.
              direction_inverted, wrong_entity_type, number_as_entity,
              self_loop, overloaded_relation, placeholder_leakage,
              resolution_miss, wrong_relation, speaker_misattribution
              (no error_type on a correct triple)
  annotator   your name (or pass --annotator to fill blank cells)
  note        optional

Labels are append-only. Posting the same sheet twice appends the rows again;
the summary uses each annotator's latest label per triple, so a repost is
harmless but shows up in triple_labels.jsonl. Each annotator should label
their own copy of the sheet, so agreement (Cohen's kappa) can be computed.
"""
import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_SHEET = Path(__file__).resolve().parents[3] / "results" / "track_a" / "label_sheet.csv"


def call(api: str, method: str, path: str, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(api.rstrip("/") + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", nargs="?", default=str(DEFAULT_SHEET))
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--annotator", default="", help="used where the annotator cell is blank")
    ap.add_argument("--dry-run", action="store_true", help="validate the sheet, post nothing")
    args = ap.parse_args()

    try:
        status, opts = call(args.api, "GET", "/labels/options")
    except urllib.error.URLError as e:
        sys.exit(f"backend not reachable at {args.api}: {e.reason}")
    judgements = set(opts["judgements"])
    error_types = {e["id"] for e in opts["error_types"]}

    with Path(args.sheet).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    todo, problems = [], []
    for i, r in enumerate(rows, start=2):           # row 1 is the header
        j = (r.get("judgement") or "").strip().lower()
        if not j:
            continue
        e = (r.get("error_type") or "").strip() or None
        a = (r.get("annotator") or "").strip() or args.annotator.strip()
        if j not in judgements:
            problems.append(f"row {i} {r['triple_id']}: judgement {j!r} not in {sorted(judgements)}")
        elif e and e not in error_types:
            problems.append(f"row {i} {r['triple_id']}: error_type {e!r} not in {sorted(error_types)}")
        elif e and j == "correct":
            problems.append(f"row {i} {r['triple_id']}: a correct triple has no error_type")
        elif not a:
            problems.append(f"row {i} {r['triple_id']}: annotator missing (fill the cell or pass --annotator)")
        else:
            todo.append({"triple_id": r["triple_id"].strip(), "judgement": j, "error_type": e,
                         "annotator": a, "note": (r.get("note") or "").strip() or None})

    print(f"{len(rows)} rows, {len(todo)} filled and valid, {len(problems)} problems, "
          f"{len(rows) - len(todo) - len(problems)} blank")
    for p in problems:
        print("  " + p)
    if problems:
        sys.exit("fix the problems above; nothing was posted")
    if args.dry_run:
        print("dry run: nothing posted")
        return

    ok = 0
    for body in todo:
        status, resp = call(args.api, "POST", "/labels", body)
        if status == 201:
            ok += 1
        else:
            print(f"  {body['triple_id']}: HTTP {status} {resp.get('detail')}")
    print(f"posted {ok}/{len(todo)}")
    status, summary = call(args.api, "GET", "/labels/summary")
    print(f"sample triples labelled: {summary['sample_triples_labelled']}/{summary['sample_size']}; "
          f"pooled precision {summary['pooled']['precision']} (Wilson 95% {summary['pooled']['wilson_95']})")


if __name__ == "__main__":
    main()
