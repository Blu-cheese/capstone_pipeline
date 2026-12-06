"""Reprocess one meeting into the DEMO COPY through the upload path (run 2, step 4).

    app/backend/venv/bin/python -m app.backend.scripts.reprocess_meeting meeting_003

Uses the running backend on :8000 exactly as the UI does: POST /meetings with
the existing diarized transcript (test_data/processed/<id>.srt), the attendee
list from the script, the frozen model and the meeting's date; waits at
Confirm speakers; saves what the naming model proposed; confirms the mapping
approved in step 2 (results/track_a/reprocess/<id>_speakers.json); waits for
the write. Writes results/track_a/reprocess/<id>_job.json (the full job record
with stage timings) and prints a summary.

Refuses unless /health on :8000 says "demo copy". If anything goes wrong while
the job waits at Confirm speakers, the job is cancelled, never left waiting.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
API = "http://127.0.0.1:8000"
OUT = REPO / "results" / "track_a" / "reprocess"
DATES = json.loads((REPO / "data" / "meeting_dates.json").read_text())
FROZEN_MODEL = "gemini-2.5-flash-lite"


def call(method: str, path: str, body: bytes = None, headers: dict = None, timeout: float = 60):
    req = urllib.request.Request(API + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def multipart(fields: dict, file_field: str, path: Path):
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{path.name}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n'.encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={b}"}


def wait(job_id: str, until: set, limit_s: float):
    t0 = time.time()
    while True:
        code, job = call("GET", f"/jobs/{job_id}")
        if code != 200:
            raise RuntimeError(f"GET /jobs/{job_id}: {code} {job}")
        if job["status"] in until:
            return job
        if time.time() - t0 > limit_s:
            raise TimeoutError(f"job {job_id} still {job['status']} after {limit_s:.0f} s")
        time.sleep(2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("meeting_id", choices=["meeting_003", "meeting_005"])
    args = ap.parse_args()
    m = args.meeting_id

    code, health = call("GET", "/health")
    if code != 200 or health.get("graph_name") != "demo copy" or not health.get("neo4j", {}).get("reachable"):
        print(f"REFUSED: the backend on :8000 is not on a reachable demo copy: {health}")
        return 2
    approved = json.loads((OUT / f"{m}_speakers.json").read_text())
    mapping, attendees = approved["mapping"], approved["script_characters"]
    transcript = REPO / "test_data" / "processed" / f"{m}.srt"
    fields = {"meeting_id": m, "kind": "transcript", "model": FROZEN_MODEL, "date": DATES[m]["date"],
              "attendees": json.dumps(attendees), "replace": "false"}
    body, headers = multipart(fields, "file", transcript)
    t_submit = time.time()
    code, job = call("POST", "/meetings", body, headers)
    if code != 202:
        print(f"upload refused: {code} {job}")
        return 1
    job_id = job["job_id"]
    print(f"submitted {m}: job {job_id} ({fields['model']}, {fields['date']}, attendees {attendees})")

    proposal = None
    try:
        job = wait(job_id, {"waiting", "failed", "cancelled", "done"}, 300)
        if job["status"] != "waiting":
            print(f"job ended before Confirm speakers: {job['status']} {job.get('error')}")
            (OUT / f"{m}_job.json").write_text(json.dumps(job, indent=2) + "\n")
            return 1
        proposal = {s["label"]: {"proposed": s["proposed"], "source": s["source"], "turns": s["turns"],
                                 "warnings": [w["message"] for w in s["warnings"]]} for s in job["speakers"]}
        print("naming model proposed:")
        for lab, p in proposal.items():
            flag = "" if p["proposed"] == mapping.get(lab) else f"   (confirmed: {mapping.get(lab)})"
            print(f"  {lab}: {p['proposed']} [{p['source']}] {p['turns']} turns{flag}"
                  + (f"  WARN {p['warnings']}" if p["warnings"] else ""))
        stage_warns = [w["message"] for w in job["stages"]["confirm_speakers"]["warnings"]]
        code, conf = call("POST", f"/jobs/{job_id}/speakers", json.dumps({"mapping": mapping}).encode(),
                          {"Content-Type": "application/json"})
        if code != 200:
            raise RuntimeError(f"confirm refused: {code} {conf}")
        print(f"confirmed: {mapping}")
    except BaseException as e:
        code, cur = call("GET", f"/jobs/{job_id}")
        if code == 200 and cur["status"] == "waiting":
            c, _ = call("POST", f"/jobs/{job_id}/cancel")
            print(f"cancelled the waiting job ({c})")
        print(f"ERROR: {type(e).__name__}: {e}")
        return 1

    job = wait(job_id, {"done", "failed", "cancelled"}, 1800)
    elapsed = round(time.time() - t_submit, 1)
    record = {"meeting_id": m, "submitted": fields, "transcript": str(transcript.relative_to(REPO)),
              "naming_proposal": proposal, "confirm_stage_warnings": stage_warns, "confirmed_mapping": mapping,
              "wall_clock_s_submit_to_end": elapsed, "job": job}
    (OUT / f"{m}_job.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"job {job['status']} after {elapsed} s (includes the time spent waiting for this script to confirm)")
    for s in job["stage_order"]:
        st = job["stages"][s]
        print(f"  {s:<17} {st['status']:<8} {st.get('elapsed_s')} s  {st.get('counter') or ''}"
              + (f"  warnings: {[w['message'] for w in st['warnings']]}" if st["warnings"] else ""))
    print(f"  result: {job.get('result')}")
    if job.get("error"):
        print(f"  error: {job['error']}")
    return 0 if job["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
