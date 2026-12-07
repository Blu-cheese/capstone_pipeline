#!/usr/bin/env bash
# Smoke test for the panel demo (run 4). About a minute and a half.
#
#   scripts/demo_smoke.sh
#
# Needs: capstone-neo4j-demo running (capstone-neo4j stopped), .env with
# TRACK_A_GRAPH=demo, and the backend on :8000 (docs/DEMO.md section 1).
#
# 1. Resets the demo copy to demo-ready (scripts/reset_demo_graph.sh).
# 2. Runs the checks in app/backend/scripts/demo_smoke.py, one PASS or FAIL line
#    each: /health (demo copy, Neo4j up, MiniLM loaded); the 5 meetings with 003
#    and 005 reprocessed; demo/broken_transcript.txt fails at Parse with nothing
#    written; the showcase question cites all 5 meetings; an off-topic question is
#    caught; a write attempt is refused; an uncovered topic gets "No answer in
#    these meetings"; a meta question is answered with mode meta.
# 3. Resets the demo copy again, so nothing from the smoke test stays in the graph.
#
# Never uploads meeting_006. Calls Gemini only through /ask (4 questions).
# The failed smoke upload ("smoke_test_broken") shows in the Meetings tracker for
# 30 minutes afterwards: run this at least 30 minutes before the panel.
# Exit 0 only if every check passed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=app/backend/venv/bin/python
LOG=$(mktemp -t demo_smoke_reset)
T0=$(date +%s)

reset() {   # $1: "start" or "end"
  if scripts/reset_demo_graph.sh >"$LOG" 2>&1; then
    echo "PASS  reset ($1): $(grep -E '^PASS: demo copy' "$LOG")"
    return 0
  fi
  echo "FAIL  reset ($1): $(grep -E 'REFUSED|FAIL' "$LOG" | head -3 | tr '\n' ' ')"
  return 1
}

echo "Demo smoke test, $(date '+%a %d %b %Y %H:%M'), code $(git rev-parse --short HEAD 2>/dev/null)"
if ! reset start; then
  echo "RESULT: FAIL (the demo copy could not be reset; see docs/DEMO.md section 4)"
  rm -f "$LOG"
  exit 1
fi

"$PY" -m app.backend.scripts.demo_smoke
FAILS=$?

reset end || FAILS=$((FAILS + 1))
rm -f "$LOG"
echo "Took $(( $(date +%s) - T0 )) s. The Meetings tracker shows the failed smoke upload for 30 minutes."
if [ "$FAILS" -eq 0 ]; then
  echo "RESULT: PASS (every check)"
  exit 0
fi
echo "RESULT: FAIL ($FAILS failed)"
exit 1
