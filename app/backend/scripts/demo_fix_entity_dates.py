"""Set entity first/last dates from their relations on the DEMO COPY (run 2, step 5).

    app/backend/venv/bin/python -m app.backend.scripts.demo_fix_entity_dates [--dry-run]

Why: the write statement (graph/neo4j_graph.py triple_statement) sets
last_seen / last_meeting on every write, whatever the meeting's date, and only
sets first_* when it creates the entity. Built in date order (the measured
graph) that is right. Run 2 deleted 003 and 005 and wrote them again after 004,
so some entities kept last_* pointing at a deleted meeting, or got 003 although
they also appear in the later 004. This sets, for each entity whose values
disagree, first_* to the earliest and last_* to the latest meeting its
RELATION edges come from (by meeting_date, then meeting id): what writing the
meetings in date order gives. Nothing else is touched. Refuses unless on the
demo copy (same guard as demo_delete_meetings). Every change, old and new, goes
to results/track_a/reprocess/entity_dates_fix.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from .. import config, db
from .demo_delete_meetings import check_demo

FIELDS = ("first_seen", "first_meeting", "last_seen", "last_meeting")


def planned() -> list:
    rows = db.read("""MATCH (e:Entity)-[r:RELATION]-()
        WITH e, collect(DISTINCT [r.meeting_date, r.source_meeting]) AS ms
        RETURN e.name AS name, e.first_seen AS first_seen, e.first_meeting AS first_meeting,
               e.last_seen AS last_seen, e.last_meeting AS last_meeting, ms""")
    out = []
    for r in rows:
        ms = sorted(r["ms"])
        want = {"first_seen": ms[0][0], "first_meeting": ms[0][1], "last_seen": ms[-1][0], "last_meeting": ms[-1][1]}
        old = {k: r[k] for k in FIELDS}
        if old != want:
            out.append({"entity": r["name"], "old": old, "new": want,
                        "changed": sorted(k for k in FIELDS if old[k] != want[k])})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    guard = check_demo()
    changes = planned()
    for c in changes:
        print(f"  {c['entity']}: " + ", ".join(f"{k} {c['old'][k]} -> {c['new'][k]}" for k in c["changed"]))
    print(f"{len(changes)} entities to change")
    if args.dry_run or not changes:
        return 0

    def tx_fn(tx):
        n = 0
        for c in changes:
            n += tx.run("""MATCH (e:Entity {name: $name})
                WHERE e.first_seen = $o.first_seen AND e.first_meeting = $o.first_meeting
                  AND e.last_seen = $o.last_seen AND e.last_meeting = $o.last_meeting
                SET e.first_seen = $w.first_seen, e.first_meeting = $w.first_meeting,
                    e.last_seen = $w.last_seen, e.last_meeting = $w.last_meeting
                RETURN count(e) AS n""", name=c["entity"], o=c["old"], w=c["new"]).single()["n"]
        if n != len(changes):
            raise RuntimeError(f"changed {n} entities, expected {len(changes)}; rolled back")
        return n

    check_demo()
    with db.get_driver().session() as s:
        n = s.execute_write(tx_fn)
    left = planned()
    path = config.RESULTS / "reprocess" / "entity_dates_fix.json"
    path.write_text(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "guard": guard,
                                "rule": "first_* = earliest, last_* = latest meeting of the entity's RELATION edges "
                                        "(by meeting_date, then meeting id)",
                                "changed": n, "changes": changes, "left_after": len(left)}, indent=2) + "\n",
                    encoding="utf-8")
    print(f"changed {n}; entities still off after: {len(left)} -> {path.relative_to(config.REPO)}")
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
