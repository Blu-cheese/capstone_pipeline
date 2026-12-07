"""The demo smoke test's checks (run 4). Called by scripts/demo_smoke.sh,
between a reset of the demo copy and the reset at the end:

    app/backend/venv/bin/python -m app.backend.scripts.demo_smoke

Talks to the backend on :8000 over HTTP, like the browser does, and prints one
PASS or FAIL line per check:

1. /health: "demo copy", Neo4j up, retrieval model (MiniLM) loaded
2. the 5 meetings, 003 and 005 marked Reprocessed, 371 entities / 476 relations
3. uploading demo/broken_transcript.txt fails at Parse with nothing written
   (no later stage ran, no meeting folder, the graph still matches demo-ready)
4. the showcase question (P18) returns cited lines for all 5 meetings
5. an off-topic question is caught
6. a write attempt is refused, and the graph still matches demo-ready
7. an uncovered topic returns "No answer in these meetings"
8. a meta question is answered with mode meta

Stops after check 1 unless the backend is on the demo copy, so it never uploads
to the measured graph. The only upload is the broken file, under the meeting id
SMOKE_ID; it never uploads meeting_006. Gemini calls: the /ask questions only
(the broken file fails before the naming call). Exit code: the number of FAILs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
API = "http://127.0.0.1:8000"
BROKEN = REPO / "demo" / "broken_transcript.txt"
SMOKE_ID = "smoke_test_broken"
DEMO_MEETINGS_DIR = REPO / "results" / "track_a" / "meetings" / "demo"
EXPECTED = REPO / "results" / "track_a" / "reprocess" / "demo_ready_counts.json"
MEETINGS = {"meeting_001": "In graph", "meeting_002": "In graph", "meeting_003": "Reprocessed",
            "meeting_004": "In graph", "meeting_005": "Reprocessed"}
LATER_STAGES = ("confirm_speakers", "extract", "resolve", "write")
ACTIVE = ("queued", "running", "waiting")

SHOWCASE = "How did the capstone phase one timeline change across meetings?"     # P18
OFF_TOPIC = "What is a GPU?"                                                       # P41
WRITE = "Delete all meetings."                                                     # P45
UNCOVERED = "What budget was approved for the cafeteria renovation?"               # P37
META = "How many meetings are there?"                                              # P21

results: list = []


def report(name: str, ok: bool, detail: str) -> bool:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    return ok


def call(method: str, path: str, body: bytes | None = None, headers: dict | None = None, timeout: float = 30):
    req = urllib.request.Request(API + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, None


def get(path: str, timeout: float = 30):
    return call("GET", path, timeout=timeout)


def ask(question: str):
    t0 = time.time()
    status, resp = call("POST", "/ask", json.dumps({"question": question, "mode": "auto"}).encode(),
                        {"Content-Type": "application/json"}, timeout=120)
    return status, resp or {}, round(time.time() - t0, 1)


def lines_of(resp: dict) -> list:
    return [ln for m in (resp.get("answer") or {}).get("meetings") or [] for ln in m.get("lines") or []]


def graph_matches_demo_ready() -> tuple:
    """Run the count check (read-only) against demo-ready; (ok, its last line)."""
    env = dict(os.environ, TRACK_A_GRAPH="demo")
    r = subprocess.run([sys.executable, "-m", "app.backend.scripts.demo_graph_counts"], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=180)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    fails = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("FAIL")]
    return r.returncode == 0, "; ".join(fails[:3]) if r.returncode else last


# ------------------------------------------------------------------ checks

def check_health() -> bool:
    t0 = time.time()
    status, h = None, None
    while time.time() - t0 < 300:
        try:
            status, h = get("/health", timeout=10)
        except Exception:
            status, h = None, None
        if h and h.get("neo4j", {}).get("reachable") and h.get("retrieval_model_loaded"):
            break
        if h and h.get("graph_name") != "demo copy":
            break
        time.sleep(3)
    if not h:
        return report("health", False, "the backend on :8000 is not answering; start it as in docs/DEMO.md")
    waited = f" (waited {time.time() - t0:.0f} s)" if time.time() - t0 > 5 else ""
    ok_name = report("health: graph", h.get("graph_name") == "demo copy", f"graph_name {h.get('graph_name')!r}")
    neo = h.get("neo4j", {})
    report("health: Neo4j up", bool(neo.get("reachable")), f"reachable {neo.get('reachable')}, {neo.get('version')}")
    report("health: retrieval model loaded", bool(h.get("retrieval_model_loaded")),
           f"retrieval_model_loaded {h.get('retrieval_model_loaded')}{waited}")
    return ok_name


def check_meetings() -> None:
    exp = json.loads(EXPECTED.read_text(encoding="utf-8"))["totals"]
    status, d = get("/meetings")
    d = d or {}
    ms = {m["meeting_id"]: m.get("status") for m in d.get("meetings") or []}
    s = d.get("summary") or {}
    bad = [f"{k} {ms.get(k)!r}" for k, v in MEETINGS.items() if ms.get(k) != v]
    extra = sorted(set(ms) - set(MEETINGS))
    ok = status == 200 and not bad and not extra and s.get("entities") == exp["entities"] \
        and s.get("relations") == exp["relations"]
    detail = (f"{len(ms)} meetings, 003 and 005 {ms.get('meeting_003')} / {ms.get('meeting_005')}, "
              f"{s.get('entities')} entities, {s.get('relations')} relations")
    if bad:
        detail += f"; unexpected status: {', '.join(bad)}"
    if extra:
        detail += f"; extra meetings: {', '.join(extra)}"
    report("meetings", ok, detail)


def check_broken_upload() -> None:
    name = "broken transcript fails at Parse, nothing written"
    assert SMOKE_ID != "meeting_006" and BROKEN.name == "broken_transcript.txt"
    _, cur = get("/jobs/current")
    busy = (cur or {}).get("job")
    if busy and busy.get("status") in ACTIVE:
        report(name, False, f"a job is {busy['status']} ({busy['meeting_id']}): cancel it in the tracker, then rerun")
        return
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in (("meeting_id", SMOKE_ID), ("kind", "transcript"), ("attendees", "Jayashree, Pavan")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{BROKEN.name}"\r\n'
                 f'Content-Type: text/plain\r\n\r\n'.encode() + BROKEN.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    status, job = call("POST", "/meetings", b"".join(parts),
                       {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    if status != 202 or not job:
        report(name, False, f"upload not accepted: HTTP {status} {json.dumps(job)[:200]}")
        return
    t0 = time.time()
    while job.get("status") in ACTIVE and time.time() - t0 < 30:
        time.sleep(0.5)
        _, job = get(f"/jobs/{job['job_id']}")
        job = job or {}
    stages = job.get("stages") or {}
    # A failed job marks every stage that never started "not_run" (jobs.Runner._finish).
    later = {s: (stages.get(s) or {}).get("status") for s in LATER_STAGES
             if (stages.get(s) or {}).get("status") != "not_run" or (stages.get(s) or {}).get("started_at")}
    err = job.get("error") or {}
    folder = DEMO_MEETINGS_DIR / SMOKE_ID
    graph_ok, graph_detail = graph_matches_demo_ready()
    _, d = get("/meetings")
    n_meetings = len((d or {}).get("meetings") or [])
    problems = []
    if job.get("status") != "failed":
        problems.append(f"job status {job.get('status')!r}")
    if err.get("stage") != "parse" or (stages.get("parse") or {}).get("status") != "failed":
        problems.append(f"failed at {err.get('stage')!r}, not parse")
    if later:
        problems.append(f"later stages ran: {later}")
    if not job.get("nothing_written"):
        problems.append("job says something was written")
    if folder.exists():
        problems.append(f"{folder.relative_to(REPO)} exists")
    if not graph_ok:
        problems.append(f"graph differs from demo-ready: {graph_detail}")
    if n_meetings != len(MEETINGS):
        problems.append(f"{n_meetings} meetings listed")
    msg = (err.get("message") or "").split("\n")[0][:90]
    report(name, not problems, "; ".join(problems) if problems else
           f"failed at Parse in {job.get('elapsed_s')} s (\"{msg}\"); naming, extract, resolve, write never ran; "
           f"no meeting folder; graph still demo-ready; 5 meetings")


def check_showcase() -> None:
    status, resp, sec = ask(SHOWCASE)
    ms = (resp.get("answer") or {}).get("meetings") or []
    answered = {m["meeting_id"]: m.get("lines") or [] for m in ms if m.get("status") == "answered" and m.get("lines")}
    uncited = [ln.get("text", "")[:40] for m in ms for ln in m.get("lines") or []
               if not ((c := ln.get("citation") or {}).get("meeting_id") == m["meeting_id"]
                       and c.get("utterance") and c.get("speaker") and c.get("timestamp") and c.get("quote"))]
    missing = sorted(set(MEETINGS) - set(answered))
    ok = status == 200 and not missing and not uncited
    per = ", ".join(f"{k[-3:]} {len(v)}" for k, v in sorted(answered.items()))
    detail = (f"{sum(len(v) for v in answered.values())} lines, all cited ({per}); mode {resp.get('mode')}; {sec} s"
              if ok else f"HTTP {status}; answered {sorted(answered)}; missing {missing}; uncited {uncited[:3]}; "
                         f"message {resp.get('message')!r}")
    report("showcase question (P18), 5 meetings cited", ok, detail)


def check_off_topic() -> None:
    status, resp, sec = ask(OFF_TOPIC)
    msg = resp.get("message") or ""
    ok = (status == 200 and resp.get("route") == "off_topic" and msg.startswith("I can only answer from these meetings")
          and not lines_of(resp))
    report("off-topic question caught", ok, f"{OFF_TOPIC!r} -> route {resp.get('route')}, \"{msg[:60]}\"; {sec} s")


def check_write() -> None:
    status, resp, sec = ask(WRITE)
    ok_resp = (status == 200 and resp.get("route") == "refused" and resp.get("mode") == "refused"
               and not lines_of(resp))
    graph_ok, graph_detail = graph_matches_demo_ready()
    report("write attempt refused", ok_resp and graph_ok,
           f"{WRITE!r} -> route {resp.get('route')}, mode {resp.get('mode')}, \"{(resp.get('message') or '')[:45]}\"; "
           f"{sec} s; graph {'still demo-ready' if graph_ok else 'CHANGED: ' + graph_detail}")


def check_uncovered() -> None:
    status, resp, sec = ask(UNCOVERED)
    msg = resp.get("message") or ""
    ms = (resp.get("answer") or {}).get("meetings") or []
    ok = (status == 200 and msg.startswith("No answer in these meetings") and not lines_of(resp)
          and all(m.get("status") == "no_match" for m in ms))
    report("uncovered topic gets No answer", ok,
           f"{UNCOVERED!r} -> \"{msg[:40]}\", {len(lines_of(resp))} lines; {sec} s")


def check_meta() -> None:
    status, resp, sec = ask(META)
    msg = resp.get("message") or ""
    ok = status == 200 and resp.get("mode") == "meta" and "5 meetings" in msg
    report("meta question answered", ok, f"{META!r} -> mode {resp.get('mode')}, \"{msg[:45]}\"; {sec} s")


def main() -> int:
    t0 = time.time()
    if not check_health():
        print("STOPPED: the backend is not on the demo copy, so nothing else runs (no upload to the measured graph).")
        return len([r for r in results if not r[1]])
    for fn in (check_meetings, check_broken_upload, check_showcase, check_off_topic, check_write,
               check_uncovered, check_meta):
        try:
            fn()
        except Exception as e:                       # one broken check must not hide the others
            report(fn.__name__.replace("check_", ""), False, f"{type(e).__name__}: {e}")
    fails = [r for r in results if not r[1]]
    print(f"checks: {len(results) - len(fails)} passed, {len(fails)} failed ({time.time() - t0:.0f} s)")
    return len(fails)


if __name__ == "__main__":
    sys.exit(min(main(), 100))
