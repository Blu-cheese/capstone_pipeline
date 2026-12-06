"""Delete meetings from the DEMO COPY of the graph (run 2, step 3).

    app/backend/venv/bin/python -m app.backend.scripts.demo_delete_meetings meeting_003 meeting_005 [--dry-run]

Refuses unless all of these hold:
  - this process's config is the demo copy ("demo copy", bolt port 7688, not
    the measured graph);
  - the backend on :8000 reports graph "demo copy" in /health;
  - the main container capstone-neo4j is not running and capstone-neo4j-demo is.

Deletes, in one transaction: the meetings' RELATION edges, their :Chunk nodes
with their MENTIONED_IN edges, and the entities they touched that are left
with no RELATION and no MENTIONED_IN (ingest.delete_meetings). It first runs
the same transaction and rolls it back, then runs it for real and checks the
counts match. Before and after, it snapshots every meeting (the app's own
per-meeting stats plus hashes of each meeting's relations, chunks, mentions and
first-seen entities) and checks the other meetings didn't move.
Writes results/track_a/reprocess/delete_<ids>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urlparse

from .. import config, db, ingest, stats

ALL = ["meeting_001", "meeting_002", "meeting_003", "meeting_004", "meeting_005"]
DEMO_PORT = urlparse(config.GRAPHS["demo"]["uri"]).port
BACKEND = "http://127.0.0.1:8000/health"


def refuse(msg: str) -> None:
    print(f"REFUSED: {msg}")
    raise SystemExit(2)


def container_running(name: str) -> bool:
    out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name],
                         capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() == "true"


def check_demo() -> dict:
    port = urlparse(config.NEO4J_URI).port
    if config.GRAPH_NAME != "demo copy" or config.is_measured_graph() or port != DEMO_PORT:
        refuse(f"this process is on graph {config.GRAPH_NAME!r} at {config.NEO4J_URI}, not the demo copy "
               f"on port {DEMO_PORT}")
    try:
        with urllib.request.urlopen(BACKEND, timeout=5) as r:
            health = json.load(r)
    except Exception as e:
        refuse(f"the backend on :8000 did not answer /health ({type(e).__name__})")
    if health.get("graph_name") != "demo copy":
        refuse(f"the backend on :8000 says graph {health.get('graph_name')!r}, not 'demo copy'")
    if container_running("capstone-neo4j"):
        refuse("the main container capstone-neo4j is running; stop it with `docker stop -t 60 capstone-neo4j`")
    if not container_running("capstone-neo4j-demo"):
        refuse("capstone-neo4j-demo is not running")
    return {"graph_name": config.GRAPH_NAME, "uri": config.NEO4J_URI, "backend_health_graph": health["graph_name"],
            "capstone-neo4j": "stopped", "capstone-neo4j-demo": "running"}


def _hash(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()[:16]


def snapshot() -> dict:
    out = {}
    app_stats = stats.compute_stats(run_checks=False, meetings=ALL)["by_meeting"]
    for m in ALL:
        rel = db.read("""MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE r.source_meeting = $m
                         RETURN a.name AS s, r.type AS t, b.name AS o, r.utterance_time AS u, r.confidence AS c,
                                r.stated_at AS st, r.meeting_date AS d, r.ingested_at AS i, r.chunk_ids AS k
                         ORDER BY s, t, o, u""", m=m)
        chk = db.read("""MATCH (k:Chunk {meeting_id: $m}) RETURN k.chunk_id AS id, k.text AS x, k.speakers AS sp,
                         k.embedding_model AS em ORDER BY id""", m=m)
        men = db.read("""MATCH (e:Entity)-[:MENTIONED_IN]->(k:Chunk {meeting_id: $m})
                         RETURN e.name AS e, k.chunk_id AS k ORDER BY e, k""", m=m)
        ent = db.read("""MATCH (e:Entity {first_meeting: $m}) RETURN e.name AS n, e.type AS t, labels(e) AS l,
                         e.first_seen AS fs, e.last_seen AS ls, e.last_meeting AS lm, e.resolved_date AS rd
                         ORDER BY n""", m=m)
        app = app_stats.get(m)
        out[m] = {
            "relations": len(rel), "chunks": len(chk), "mentions": len(men), "entities_first_seen": len(ent),
            "discussed": (app or {}).get("discussed", 0), "discussed_share": (app or {}).get("discussed_share"),
            "entities_touched": (app or {}).get("entities_touched", 0),
            "relation_types": (app or {}).get("relation_types", {}),
            "hash_relations": _hash(rel), "hash_chunks": _hash(chk), "hash_mentions": _hash(men),
            "hash_first_seen_entities": _hash(ent),
        }
    tot = db.read("""CALL () { MATCH (e:Entity) RETURN count(e) AS entities }
                     CALL () { MATCH (:Entity)-[r:RELATION]->(:Entity) RETURN count(r) AS relations }
                     CALL () { MATCH (:Entity)-[r:RELATION {type: 'discussed'}]->(:Entity) RETURN count(r) AS discussed }
                     CALL () { MATCH (k:Chunk) RETURN count(k) AS chunks }
                     CALL () { MATCH ()-[m:MENTIONED_IN]->() RETURN count(m) AS mentions }
                     CALL () { MATCH (e:Entity) WHERE NOT (e)-[:RELATION]-() RETURN count(e) AS isolated }
                     CALL () { MATCH (n:Meeting) RETURN count(n) AS meeting_nodes }
                     CALL () { MATCH ()-[a:APPEARS_IN]->() RETURN count(a) AS appears_in }
                     RETURN entities, relations, discussed, chunks, mentions, isolated, meeting_nodes, appears_in""")[0]
    return {"meetings": out, "totals": tot}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("meetings", nargs="+", choices=ALL)
    ap.add_argument("--dry-run", action="store_true", help="roll back instead of committing")
    args = ap.parse_args()
    target = sorted(set(args.meetings))
    guard = check_demo()
    print(f"connected to the demo copy: {guard}")

    before = snapshot()
    with db.get_driver().session() as s:
        tx = s.begin_transaction()
        try:
            dry = ingest.delete_meetings(tx, target)
        finally:
            tx.rollback()
    print(f"dry run (rolled back): {dry}")
    if snapshot() != before:
        print("ERROR: the graph changed during the dry run")
        return 1
    if args.dry_run:
        return 0

    check_demo()
    with db.get_driver().session() as s:
        done = s.execute_write(lambda tx: ingest.delete_meetings(tx, target))
    print(f"deleted (committed):   {done}")
    after = snapshot()

    others = [m for m in ALL if m not in target]
    unchanged = {m: before["meetings"][m] == after["meetings"][m] for m in others}
    diffs = {m: {k: [before["meetings"][m][k], after["meetings"][m][k]] for k in before["meetings"][m]
                 if before["meetings"][m][k] != after["meetings"][m][k]} for m in others if not unchanged[m]}
    gone = {m: {k: after["meetings"][m][k] for k in ("relations", "chunks", "mentions")} for m in target}
    ok = (all(unchanged.values()) and done == dry and all(not any(v.values()) for v in gone.values())
          and after["totals"]["isolated"] == 0)
    res = {
        "step": "run 2 step 3: delete meetings from the demo copy",
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "deleted_meetings": target, "guard": guard, "dry_run": dry, "deleted": done,
        "other_meetings_unchanged": unchanged, "differences": diffs, "deleted_meetings_now": gone,
        "totals_before": before["totals"], "totals_after": after["totals"],
        "before": before["meetings"], "after": after["meetings"], "ok": ok,
    }
    path = config.RESULTS / "reprocess" / f"delete_{'_'.join(m.split('_')[1] for m in target)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"other meetings unchanged: {unchanged}")
    if diffs:
        print(f"DIFFERENCES: {diffs}")
    print(f"deleted meetings now: {gone}")
    print(f"totals before: {before['totals']}")
    print(f"totals after:  {after['totals']}")
    print(f"{'OK' if ok else 'NOT OK'} -> {path.relative_to(config.REPO)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
