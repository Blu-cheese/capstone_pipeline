"""The Gate 1 GPU question N times through POST /ask on :8000 (the running
backend, so no second MiniLM in this process), each run scored with
gpu_check.score. Also lists, per run, any line from meeting_003 (the scorer
doesn't check 003; reported separately).

    app/backend/venv/bin/python -m app.backend.scripts.gpu_check_http OUT.json [--runs 3]
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8000"
QUESTION = "What GPU prices were mentioned across all meetings?"


def main() -> int:
    out = Path(sys.argv[1])
    n = int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else 3
    h = json.load(urllib.request.urlopen(API + "/health", timeout=10))
    if h.get("graph_name") != "demo copy" or not h.get("retrieval_model_loaded"):
        print(f"REFUSED: need the demo copy with MiniLM loaded: {h}")
        return 2
    from .gpu_check import score
    runs = []
    for i in range(1, n + 1):
        req = urllib.request.Request(API + "/ask", data=json.dumps({"question": QUESTION}).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        resp = json.load(urllib.request.urlopen(req, timeout=60))
        dt = round(time.time() - t, 2)
        s = score(resp)
        lines_003 = [l["text"] for m in resp["answer"]["meetings"] if m["meeting_id"] == "meeting_003" for l in m["lines"]]
        runs.append({"run": i, "latency_s": dt, "score": s, "lines_003": lines_003, "response": resp})
        print(f"=== run {i}: {'PASS' if s['pass'] else 'FAIL'} {dt}s mode={resp['mode']} "
              f"lines={resp['answer']['lines_returned']} no_amount={resp['answer'].get('gate_no_amount')}")
        for k, v in s["checks"].items():
            print(f"   {'ok ' if v else 'NO '} {k}")
        for k, v in s["nice_to_have"].items():
            print(f"   {'+  ' if v else '-  '} {k} (nice to have)")
        for m in resp["answer"]["meetings"]:
            for l in m["lines"]:
                print(f"     {m['meeting_id'][-3:]} {l['citation']['utterance']} {l['text']}")
            if m["status"] == "no_match":
                print(f"     {m['meeting_id'][-3:]} no match: {m['reason']} | notes {m.get('gate_notes')!r}")
    out.write_text(json.dumps({"_note": __doc__.split("\n\n")[0], "question": QUESTION, "health": h,
                               "all_pass": all(r["score"]["pass"] for r in runs), "runs": runs}, indent=1) + "\n",
                   encoding="utf-8")
    print(f"ALL RUNS PASS: {all(r['score']['pass'] for r in runs)}; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
