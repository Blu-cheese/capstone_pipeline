"""Check the DEMO COPY's counts against demo-ready (run 2, step 6).

    TRACK_A_GRAPH=demo app/backend/venv/bin/python -m app.backend.scripts.demo_graph_counts

Called by scripts/reset_demo_graph.sh after a restore. Read-only. Refuses
unless this process is on the demo copy (port 7688). Waits up to 90 s for
Neo4j and the vector index, then compares the totals and per-meeting counts
with results/track_a/reprocess/demo_ready_counts.json. Exit 0 only if they match.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from urllib.parse import urlparse

from .. import config, db
from .demo_delete_meetings import DEMO_PORT, snapshot

EXPECTED = config.RESULTS / "reprocess" / "demo_ready_counts.json"


def main() -> int:
    if config.GRAPH_NAME != "demo copy" or config.is_measured_graph() or urlparse(config.NEO4J_URI).port != DEMO_PORT:
        print(f"REFUSED: on graph {config.GRAPH_NAME!r} at {config.NEO4J_URI}; run with TRACK_A_GRAPH=demo")
        return 2
    logging.getLogger("neo4j").setLevel(logging.ERROR)   # quiet the driver's retries while Neo4j starts
    exp = json.loads(EXPECTED.read_text())
    t0 = time.time()
    while True:
        try:
            idx = db.read("SHOW INDEXES YIELD name, state WHERE name = 'chunk_embedding' RETURN state")
            if idx and idx[0]["state"] == "ONLINE":
                break
        except Exception:
            pass
        if time.time() - t0 > 90:
            print("FAIL: Neo4j or the vector index not ready after 90 s")
            return 1
        time.sleep(2)
    s = snapshot()
    got_pm = {m: {k: v[k] for k in ("relations", "chunks", "mentions", "discussed")} for m, v in s["meetings"].items()}
    ok = True
    for k, want in exp["totals"].items():
        got = s["totals"].get(k)
        ok &= got == want
        print(f"  {'PASS' if got == want else 'FAIL'}  {k}: {got}" + ("" if got == want else f" (demo-ready: {want})"))
    for m, want in exp["per_meeting"].items():
        got = got_pm.get(m)
        ok &= got == want
        print(f"  {'PASS' if got == want else 'FAIL'}  {m}: {got}" + ("" if got == want else f" (demo-ready: {want})"))
    extra = sorted(set(got_pm) - set(exp["per_meeting"]))
    print(f"  vector index chunk_embedding: ONLINE")
    print(f"{'PASS' if ok else 'FAIL'}: demo copy {'matches' if ok else 'does NOT match'} demo-ready "
          f"({s['totals']['entities']} entities, {s['totals']['relations']} relations)")
    return 0 if ok and not extra else 1


if __name__ == "__main__":
    sys.exit(main())
