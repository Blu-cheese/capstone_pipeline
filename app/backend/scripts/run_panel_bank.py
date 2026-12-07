"""Run the panel question bank through POST /ask (run 3, steps 3 and 5).

    app/backend/venv/bin/python -m app.backend.scripts.run_panel_bank results/track_a/panel_bank/baseline.json

Sends every question in docs/panel_questions.json once to the running backend
on :8000, mode auto, one request at a time, and logs per question: mode,
latency, error, empty answer, lines dropped for missing citations (and, after
step 4, for failing the relevance gate), Cypher errors, and whether every
meeting in scope was either answered or listed as no match. Saves the raw
responses with the summary. Refuses unless /health says "demo copy". Prints
counts per category and p50 / p95 latency. Doesn't judge any answer.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
API = "http://127.0.0.1:8000"
BANK = REPO / "docs" / "panel_questions.json"


def get(path: str):
    with urllib.request.urlopen(API + path, timeout=30) as r:
        return json.load(r)


def pct(xs, p):
    """Nearest-rank percentile."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def row_for(q: dict, status, resp, err, latency) -> dict:
    row = {"id": q["id"], "category": q["category"], "question": q["question"], "latency_s": latency,
           "http_status": status, "error": err}
    if resp is None:
        return row
    ans = resp.get("answer") or {}
    ms = ans.get("meetings") or []
    scope = resp.get("meetings_in_scope") or []
    cy = resp.get("cypher") or {}
    attempts = cy.get("attempts") or []
    row.update({
        "mode": resp.get("mode"),
        "route": resp.get("route"),
        "message": resp.get("message"),
        "lines_returned": ans.get("lines_returned", sum(len(m.get("lines") or []) for m in ms)),
        "empty_answer": not any(m.get("lines") for m in ms) and not (ans.get("meta_lines") or []),
        "lines_dropped_uncited": ans.get("lines_dropped_uncited", 0),
        "lines_dropped_irrelevant": ans.get("lines_dropped_irrelevant"),
        "cypher_error": cy.get("error"),
        "cypher_attempt_errors": sum(1 for a in attempts if a.get("outcome") in ("error", "rejected_write")),
        "cypher_rejected_write": bool(cy.get("rejected_write")),
        "meetings_in_scope": scope,
        "all_meetings_accounted": (len(ms) == len(scope)
                                   and all(m.get("status") in ("answered", "no_match") for m in ms))
                                  if scope else None,
        "answered_meetings": [m["meeting_id"] for m in ms if m.get("status") == "answered"],
        "stages": resp.get("stages"),
        "server_timing_ms": resp.get("timing"),
        "response": resp,
    })
    return row


def summarise(rows: list) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    out = {}
    for cat, rs in list(by.items()) + [("ALL", rows)]:
        lat = [r["latency_s"] for r in rs]
        out[cat] = {
            "n": len(rs),
            "http_errors": sum(1 for r in rs if r["http_status"] != 200),
            "empty_answer": sum(1 for r in rs if r.get("empty_answer")),
            "lines_returned": sum(r.get("lines_returned") or 0 for r in rs),
            "lines_dropped_uncited": sum(r.get("lines_dropped_uncited") or 0 for r in rs),
            "lines_dropped_irrelevant": sum(r.get("lines_dropped_irrelevant") or 0 for r in rs),
            "cypher_error": sum(1 for r in rs if r.get("cypher_error")),
            "all_meetings_accounted": sum(1 for r in rs if r.get("all_meetings_accounted") is True),
            "not_accounted": sum(1 for r in rs if r.get("all_meetings_accounted") is False),
            "modes": dict(Counter(str(r.get("mode")) for r in rs)),
            "latency_p50_s": pct(lat, 50), "latency_p95_s": pct(lat, 95), "latency_max_s": max(lat) if lat else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    health = get("/health")
    if health.get("graph_name") != "demo copy" or not health.get("neo4j", {}).get("reachable"):
        print(f"REFUSED: the backend on :8000 is not on a reachable demo copy: {health}")
        return 2
    t_wait = time.time()
    while not health.get("retrieval_model_loaded", True):      # don't time the model load
        if time.time() - t_wait > 900:
            print("REFUSED: MiniLM still not loaded after 15 minutes")
            return 2
        time.sleep(5)
        health = get("/health")
    if time.time() - t_wait > 1:
        print(f"waited {time.time() - t_wait:.0f} s for the backend to load MiniLM")
    bank = json.loads(BANK.read_text())
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for q in bank["questions"]:
        body = json.dumps({"question": q["question"], "mode": "auto"}).encode()
        req = urllib.request.Request(API + "/ask", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                status, resp, err = r.status, json.loads(r.read()), None
        except urllib.error.HTTPError as e:
            status, resp, err = e.code, None, e.read().decode(errors="replace")[:1000]
        except Exception as e:
            status, resp, err = None, None, f"{type(e).__name__}: {e}"
        row = row_for(q, status, resp, err, round(time.time() - t0, 2))
        rows.append(row)
        print(f"{q['id']} {q['category']:<12} {row['latency_s']:>6.2f}s  http {status}  mode {row.get('mode')!s:<16} "
              f"lines {row.get('lines_returned')}  dropped {row.get('lines_dropped_uncited')}"
              f"{' CYPHER-ERR' if row.get('cypher_error') else ''}{'  ERR ' + err[:80] if err else ''}")
    summary = summarise(rows)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "app", "query.py"], capture_output=True, text=True,
                           cwd=REPO).stdout.strip()
    out = {"label": args.label, "started": started,
           "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "code": {"head": head, "app_tree_clean": dirty == ""}, "health": health,
           "bank": {"path": str(BANK.relative_to(REPO)), "n": len(bank["questions"])},
           "request": {"mode": "auto", "meetings": "not sent (all meetings in the live graph)", "client_timeout_s": 120},
           "summary": summary, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{'category':<12} {'n':>2} {'err':>3} {'empty':>5} {'lines':>5} {'drop':>4} {'cyErr':>5} {'acct':>4}  p50    p95   modes")
    for cat, s in summary.items():
        print(f"{cat:<12} {s['n']:>2} {s['http_errors']:>3} {s['empty_answer']:>5} {s['lines_returned']:>5} "
              f"{s['lines_dropped_uncited']:>4} {s['cypher_error']:>5} {s['all_meetings_accounted']:>4}  "
              f"{s['latency_p50_s']:>5}  {s['latency_p95_s']:>5}  {s['modes']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
