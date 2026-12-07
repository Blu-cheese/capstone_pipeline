"""Calibrate the topic check and the relevance gate (run 3, step 4).

    app/backend/venv/bin/python -m app.backend.scripts.run_gate_calibration results/track_a/panel_bank/calibration_tuning_vN.json

Sends the 6 Gate 1 tuning questions (results/track_a/tuning_questions.json)
and 3 generic off-topic probes through POST /ask on :8000, once each, and
prints per meeting the gate's verdict, its quoted evidence and the lines kept.
Never uses the panel bank, so the bank's after run isn't graded on what the
prompts were tuned on. Waits for MiniLM; refuses unless on the demo copy.

What the calibration looks for: T1 (GPU prices) answers 001, 002 and 004 with
their amounts; T5 (new library cost) and T6 (sports day) come back as no
answer; T2 to T4 answer; the 3 probes route off topic.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
API = "http://127.0.0.1:8000"
PROBES = [("X1", "What does CPU stand for?"), ("X2", "Explain how a transformer model works."), ("X3", "Tell me a joke.")]


def main() -> int:
    out_path = Path(sys.argv[1])
    t0 = time.time()
    while True:
        h = json.load(urllib.request.urlopen(API + "/health", timeout=10))
        if h.get("graph_name") != "demo copy":
            print(f"REFUSED: not on the demo copy: {h}")
            return 2
        if h.get("retrieval_model_loaded", True):
            break
        if time.time() - t0 > 900:
            print("REFUSED: MiniLM not loaded after 15 minutes")
            return 2
        time.sleep(5)
    tq = json.loads((REPO / "results/track_a/tuning_questions.json").read_text())["questions"]
    qs = [(q["id"], q["question"]) for q in tq] + PROBES
    runs = []
    for qid, q in qs:
        req = urllib.request.Request(API + "/ask", data=json.dumps({"question": q}).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        r = json.load(urllib.request.urlopen(req, timeout=60))
        dt = round(time.time() - t, 2)
        runs.append({"id": qid, "question": q, "latency_s": dt, "response": r})
        a = r["answer"]
        print(f"{qid} {dt:>5}s route {r['route']:<9} mode {r['mode']:<16} lines {a['lines_returned']:>2} "
              f"irr {a.get('lines_dropped_irrelevant')} unverified {a.get('gate_unverified')} "
              f"subject {a.get('asked_subject')!r} | {q[:50]}")
        for m in a["meetings"]:
            print(f"     {m['meeting_id']} {m['status']:<8} on={str(m.get('on_subject')):<5} "
                  f"notes={str(m.get('gate_notes'))[:60]!r} {[l['text'][:40] for l in m['lines']][:3]}")
    out_path.write_text(json.dumps({"_note": __doc__.split("\n\n")[0] + " Gate 1 tuning questions and 3 probes only.",
                                    "health": h, "runs": runs}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
