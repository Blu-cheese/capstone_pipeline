"""Check reprocessed meetings on the DEMO COPY (run 2, steps 4 and 5).

    app/backend/venv/bin/python -m app.backend.scripts.demo_reprocess_check meeting_003 [meeting_005]

For each reprocessed meeting: relations, chunks and MENTIONED_IN in the graph
match the job's write counts; every relation has chunk ids that exist; every
chunk's speaker names match the confirmed mapping, line by line against the
parsed transcript; no voice label is left as a name; the meeting's folder is
in results/track_a/meetings/demo/ and nothing under output/ or
test_data/processed/ changed (git). For the untouched meetings: the per-meeting
snapshot equals the one taken right after step 3's delete. Also the demo copy's
totals and discussed share, isolated entities, and entity dates
(first_meeting / last_meeting) against the meetings each entity's relations
actually come from. Read-only. Writes results/track_a/reprocess/check_<ids>.json.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone

from .. import config, db, meetings
from .demo_delete_meetings import ALL, check_demo, snapshot

OUT = config.RESULTS / "reprocess"
LINE = re.compile(r"^\[([^\]]+)\]\s*\(")


def check_meeting(m: str, after_delete: dict, snap: dict) -> dict:
    from preprocessing.transcript_parser import parse_transcript
    job = json.loads((OUT / f"{m}_job.json").read_text())
    mapping = job["confirmed_mapping"]
    res = job["job"]["result"]
    s = snap["meetings"][m]
    c = {}
    c["relations == job write"] = (s["relations"], res["relations"])
    c["chunks == job write"] = (s["chunks"], res["chunks"])
    bad_chunk_refs = db.read("""MATCH (:Entity)-[r:RELATION {source_meeting: $m}]->(:Entity)
        WHERE r.chunk_ids IS NULL OR size(r.chunk_ids) = 0
           OR any(cid IN r.chunk_ids WHERE NOT EXISTS { MATCH (:Chunk {chunk_id: cid, meeting_id: $m}) })
        RETURN count(r) AS n""", m=m)[0]["n"]
    c["relations without valid chunk ids"] = (bad_chunk_refs, 0)
    unlinked = db.read("""MATCH (a:Entity)-[r:RELATION {source_meeting: $m}]->(b:Entity)
        WHERE NOT EXISTS { MATCH (a)-[:MENTIONED_IN]->(k:Chunk) WHERE k.chunk_id IN r.chunk_ids }
           OR NOT EXISTS { MATCH (b)-[:MENTIONED_IN]->(k:Chunk) WHERE k.chunk_id IN r.chunk_ids }
        RETURN count(r) AS n""", m=m)[0]["n"]
    c["relations whose ends lack MENTIONED_IN to their chunk"] = (unlinked, 0)

    # speaker names in every chunk, line by line, against the parsed transcript and the mapping
    with contextlib.redirect_stdout(io.StringIO()):
        t = parse_transcript(str(config.REPO / job["transcript"]), m)
    utts = t.utterances
    chunks = db.read("""MATCH (k:Chunk {meeting_id: $m}) RETURN k.chunk_id AS id, k.utterance_start AS a,
        k.utterance_end AS b, k.speakers AS sp, k.speaker_ids AS sid, k.text AS text ORDER BY k.window_index""", m=m)
    wrong, lines_checked, label_leaks = [], 0, 0
    for k in chunks:
        lines = [l for l in (k["text"] or "").splitlines() if l.strip()]
        span = utts[k["a"]:k["b"]]            # utterance_end is exclusive (frozen chunks: 0..15 = 15 lines)
        if len(lines) != len(span):
            wrong.append({"chunk": k["id"], "problem": f"{len(lines)} lines vs {len(span)} utterances"})
            continue
        for line, u in zip(lines, span):
            lines_checked += 1
            want = mapping.get(u.speaker_id, u.speaker_id)
            mm = LINE.match(line)                 # chunk lines read "[Name] (12.3s): text"
            got = mm.group(1).strip() if mm else line.split(":", 1)[0].strip()
            if got != want:
                wrong.append({"chunk": k["id"], "utterance_start": u.start_time, "want": want, "got": got})
            if got.upper().startswith("SPEAKER"):
                label_leaks += 1
        pairs = dict(zip(k["sid"] or [], k["sp"] or []))
        for lab, name in pairs.items():
            if mapping.get(lab) != name:
                wrong.append({"chunk": k["id"], "speaker_ids": lab, "want": mapping.get(lab), "got": name})
    c["chunk lines whose speaker name differs from the mapping"] = (len(wrong), 0)
    c["chunk lines still showing a voice label"] = (label_leaks, 0)

    # the app reads it from its folder, and the frozen files are untouched
    folder = meetings.folder(m)
    c["folder has meeting.json"] = ((folder / "meeting.json").exists(), True)
    c["registry source"] = (meetings.source(m), "folder")
    git = subprocess.run(["git", "status", "--porcelain", "--", "output/", "test_data/processed/",
                          "data/rosters.json", "data/meeting_dates.json", "results/track_a/speaker_maps.json"],
                         capture_output=True, text=True, cwd=config.REPO).stdout.strip()
    c["output/, test_data/processed/ and frozen maps unchanged (git)"] = (git, "")
    ok = all(a == b for a, b in c.values())
    return {"checks": {k: {"value": a, "expected": b, "ok": a == b} for k, (a, b) in c.items()},
            "lines_checked": lines_checked, "speaker_mismatches": wrong[:20], "stats": s,
            "speakers_in_chunks": dict(Counter(n for k in chunks for n in (k["sp"] or []))), "ok": ok}


def _data(s: dict) -> dict:
    return {k: v for k, v in s.items() if k != "hash_first_seen_entities"}


def entity_dates() -> dict:
    """first_meeting / last_meeting vs the meetings each entity's relations come from, by meeting date."""
    rows = db.read("""MATCH (e:Entity)-[r:RELATION]-()
        WITH e, collect(DISTINCT [r.meeting_date, r.source_meeting]) AS ms
        RETURN e.name AS name, e.first_meeting AS fm, e.last_meeting AS lm, ms""")
    off_first, off_last = [], []
    for r in rows:
        ms = sorted(r["ms"])
        if r["fm"] != ms[0][1]:
            off_first.append({"entity": r["name"], "first_meeting": r["fm"], "earliest_relation": ms[0][1]})
        if r["lm"] != ms[-1][1]:
            off_last.append({"entity": r["name"], "last_meeting": r["lm"], "latest_relation": ms[-1][1]})
    return {"entities": len(rows), "first_meeting_not_earliest": len(off_first),
            "last_meeting_not_latest": len(off_last),
            "first_examples": off_first[:15], "last_examples": off_last[:15],
            "last_by_pair": dict(Counter(f"{x['last_meeting']} -> {x['latest_relation']}" for x in off_last)),
            "first_by_pair": dict(Counter(f"{x['first_meeting']} -> {x['earliest_relation']}" for x in off_first))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("meetings", nargs="+", choices=["meeting_003", "meeting_005"])
    args = ap.parse_args()
    guard = check_demo()
    after_delete = json.loads((OUT / "delete_003_005.json").read_text())
    snap = snapshot()
    untouched = [m for m in ALL if m not in ("meeting_003", "meeting_005")]
    out = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "guard": guard,
           # the meeting's own data: counts and hashes of its relations, chunks and mentions
           "untouched_unchanged_since_delete": {m: _data(snap["meetings"][m]) == _data(after_delete["after"][m])
                                                for m in untouched},
           # entity properties (first/last seen) of entities first seen there: a later write may move last_*
           "untouched_entity_props_changed": {m: snap["meetings"][m]["hash_first_seen_entities"]
                                              != after_delete["after"][m]["hash_first_seen_entities"] for m in untouched},
           "totals": snap["totals"],
           "discussed_share": round(snap["totals"]["discussed"] / snap["totals"]["relations"], 4),
           "per_meeting": {m: {k: snap["meetings"][m][k] for k in ("relations", "discussed", "discussed_share",
                                                                    "chunks", "mentions", "entities_first_seen",
                                                                    "entities_touched")} for m in ALL},
           "meetings": {m: check_meeting(m, after_delete, snap) for m in args.meetings},
           "entity_dates": entity_dates()}
    out["ok"] = (all(out["untouched_unchanged_since_delete"].values()) and snap["totals"]["isolated"] == 0
                 and all(v["ok"] for v in out["meetings"].values()))
    path = OUT / f"check_{'_'.join(m.split('_')[1] for m in args.meetings)}.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")

    for m, v in out["meetings"].items():
        print(f"== {m}: {'OK' if v['ok'] else 'NOT OK'} ({v['lines_checked']} chunk lines checked)")
        for k, r in v["checks"].items():
            print(f"  {'PASS' if r['ok'] else 'FAIL'}  {k}: {r['value']!r}" + ("" if r["ok"] else f" (expected {r['expected']!r})"))
        print(f"  speakers in chunks: {v['speakers_in_chunks']}")
        if v["speaker_mismatches"]:
            print(f"  mismatches: {v['speaker_mismatches'][:5]}")
    print(f"untouched meetings' relations, chunks, mentions unchanged since the delete: "
          f"{out['untouched_unchanged_since_delete']}")
    print(f"untouched meetings' first-seen entities had properties changed: {out['untouched_entity_props_changed']}")
    print("per meeting:")
    for m, p in out["per_meeting"].items():
        print(f"  {m}: {p}")
    print(f"totals: {out['totals']}  discussed share {out['discussed_share']}")
    ed = out["entity_dates"]
    print(f"entity dates: first_meeting not the earliest {ed['first_meeting_not_earliest']} {ed['first_by_pair']}; "
          f"last_meeting not the latest {ed['last_meeting_not_latest']} {ed['last_by_pair']}")
    print(f"{'OK' if out['ok'] else 'NOT OK'} -> {path.relative_to(config.REPO)}")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
