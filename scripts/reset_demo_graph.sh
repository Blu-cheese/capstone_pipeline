#!/usr/bin/env bash
# Reset the demo copy of the graph to demo-ready (run 2, step 6).
#
#   scripts/reset_demo_graph.sh
#
# Restores ~/capstone_dumps/neo4j_demo_ready_20261206.dump (reprocessed 003 and
# 005, no meeting_006) into the capstone-neo4j-demo container, then checks the
# counts against results/track_a/reprocess/demo_ready_counts.json.
# - Refuses while the main container (capstone-neo4j, the measured graph) runs:
#   the two never run together, and this never touches the main one.
# - Checks the dump's sha256 before loading it.
# - Uses the demo container's own image (by ID, no pulls) and its own data volume.
# - Takes about 30 s. The backend can stay up; reload the browser afterwards.
# The password never goes on a command line: the check reads it from .env.
set -euo pipefail
cd "$(dirname "$0")/.."

C=capstone-neo4j-demo
DUMP="${DEMO_READY_DUMP:-$HOME/capstone_dumps/neo4j_demo_ready_20261206.dump}"
WANT_SHA=f3421f284b3fb3c13d55d1302bdfb2c3b2a0d231ee1258c8b57e3d0c939d5c92
PY=app/backend/venv/bin/python

if [ "$(docker inspect -f '{{.State.Running}}' capstone-neo4j 2>/dev/null || true)" = "true" ]; then
  echo "REFUSED: capstone-neo4j (the measured graph) is running. Stop it first: docker stop -t 60 capstone-neo4j"
  exit 2
fi
if ! docker inspect "$C" >/dev/null 2>&1; then
  echo "REFUSED: no container named $C (see docs/DEMO.md)"
  exit 2
fi
[ -f "$DUMP" ] || { echo "REFUSED: dump not found: $DUMP"; exit 2; }
GOT_SHA=$(shasum -a 256 "$DUMP" | cut -d' ' -f1)
if [ "$GOT_SHA" != "$WANT_SHA" ]; then
  echo "REFUSED: $DUMP has sha256 $GOT_SHA, expected $WANT_SHA"
  exit 2
fi

IMAGE=$(docker inspect -f '{{.Image}}' "$C")
VOLUME=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Name}}{{end}}{{end}}' "$C")
[ -n "$VOLUME" ] || { echo "REFUSED: $C has no /data volume"; exit 2; }
echo "Restoring demo-ready into $C (volume $VOLUME, image ${IMAGE:7:12})"

docker stop -t 60 "$C" >/dev/null
docker run --rm -i --pull never -v "$VOLUME":/data "$IMAGE" \
  neo4j-admin database load --from-stdin --overwrite-destination=true neo4j < "$DUMP" 2>&1 \
  | grep -v '^Files:' || true
docker start "$C" >/dev/null
echo "Started $C; checking counts (waits for Neo4j)"

TRACK_A_GRAPH=demo "$PY" -m app.backend.scripts.demo_graph_counts

# A running backend holds pooled connections from before the restart; its first
# /health afterwards can say "unreachable" once. Use them up here, then show it.
if curl -s -o /dev/null --max-time 5 http://127.0.0.1:8000/health; then
  curl -s -o /dev/null --max-time 5 http://127.0.0.1:8000/health || true
  echo "backend :8000: $(curl -s --max-time 5 http://127.0.0.1:8000/health)"
else
  echo "backend :8000 not running (start it as in docs/DEMO.md)"
fi
