# Meeting KG: panel demo

A 5-minute walk through the Track A app, using only the 5 frozen meetings. There's no upload and no diarization during the demo. Screenshots of every step are in `docs/screenshots/`.

You need:

- The M2 with Docker Desktop.
- The `capstone-neo4j` container. It holds the frozen graph: 362 entities, 469 relations, 59 indexed chunks.
- An internet connection. The Ask screen calls Gemini 2.5 Flash-Lite with the key in `capstone_pipeline/.env`.

## 1. Start (clean start, about 1 minute)

Run each block in its own terminal, in this order.

```bash
# Terminal 1: Neo4j
open -a Docker                      # skip if Docker Desktop is already running; wait until it is up
docker start capstone-neo4j         # wait about 15 s
```

If Docker Desktop also restarts the unrelated OpenTelemetry demo containers (`frontend-proxy`, `opensearch`, ...), stop them with `docker stop <names>`. They take about 2.3 GB of the 8 GB.

```bash
# Terminal 2: backend (FastAPI, port 8000)
cd ~/Desktop/capstone_project/capstone_pipeline
TRACK_A_LABELS_FILE=/tmp/meetingkg_demo_labels.jsonl \
  app/backend/venv/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

`TRACK_A_LABELS_FILE` sends the demo's label clicks to a scratch file, so they never reach the real labels file (`results/track_a/triple_labels.jsonl`). Leave it out only for real labelling sessions.

```bash
# Terminal 3: frontend (Vite, port 5173)
cd ~/Desktop/capstone_project/capstone_pipeline/app/frontend
npm ci          # first time on a machine only
npm run dev
```

Open **http://127.0.0.1:5173**. The header should read "● Neo4j: connected".

**Pre-flight, optional (about 15 s, terminal 4):**

```bash
cd ~/Desktop/capstone_project/capstone_pipeline
app/backend/venv/bin/python -m app.backend.scripts.export_frozen_stats --check
# -> "frozen stats hold: live graph matches graph_stats_frozen.json"
```

**Warm-up:** ask the GPU question once before the panel arrives. The first transcript retrieval loads MiniLM (about 8 s), and later questions are faster.

## 2. The 5-minute path

### Meetings (30 s): `/`

- **Show:** 5 meetings, 362 entities, 469 relations, 7 speakers, and the per-meeting table.
- **Point out:** the tracker card shows the last pipeline run stage by stage: 599 speaker turns parsed, 59/59 windows extracted, 508 raw triples resolved to 469, 59 chunks indexed. The warning slot is where a broken transcript surfaces. The parser now fails loudly instead of returning 0 turns.
- **Say:** upload is switched off for the demo. New meetings go through the command-line pipeline.

### Meeting view (60 s): click `meeting_004`

- **Show:** the transcript on the left and the 104 extracted triples on the right.
- **Click** a triple, for example `Pavan — budget_for → Phase 1`. Its extraction window lights up in the transcript, and its source line ("…is now 95,000") is marked. That is the provenance: every triple points back to the window and the utterance it came from.
- **Click** a window chip (`w05`). The triples filter to that window.
- **Label 2 triples:** type a name in Annotator, click **Correct** on one, then choose an error type and click **Wrong** on another. "Sample" marks the 30 triples in the fixed precision sample.

### Graph (60 s): Graph tab

- **Point out:** "Hide discussed" is on by default; 147 of the 469 edges are the broad `discussed` relation, which the paper discusses.
- **Find** `Applied Deep Learning`. The panel shows its meetings (001, 004) and its edges. Shape is the entity type, and the ring marks the selection.
- **Click** "Show source transcript chunks". Each link opens the exact window in the meeting view.

### Ask (2 min): Ask tab

**1. "What GPU prices were mentioned across all meetings?"**

- **Expect:** "Answered from graph facts + cited transcript", with 10 lines.
  - meeting_001: 75,000 per workstation, about 3 lakhs total.
  - meeting_002: 1.12 lakhs per machine, 4.5 lakhs for four, 2.2 lakhs approved for phase 1.
  - meeting_004: 95,000 per machine, two machines 1.9 lakhs, the 1.9 lakh purchase order.
  - meeting_005: **no match**, listed explicitly.
  - This was checked 4 times at temperature 0, with identical results.
- **Point out:** every line links to the speaker and time it came from. Open the "Generated Cypher" block to show the graph query.
- **The story:** the graph alone missed the per-machine prices, because numbers don't become triples. Citing the chunks recovers them.

**2. "How did the decision on the Data Mining course change from meeting 3 to meeting 5?"**

- **Expect:** a "Graph facts + transcript retrieval" badge.
  - meeting_003: the proposal to replace data mining, Kumar asked for a justification, the decision postponed.
  - meeting_005: merged with statistical learning into one course, co-taught by Meera and Kumar, approved.
  - Meetings 001, 002 and 004: no match.
- **Known flaw:** one meeting_003 line says data mining "was replaced by the statistical learning course". That's a wrong graph fact: at 01:11 Priya is describing her own institution. Leave it if nobody asks; if asked, it's an example of why every line carries a citation you can check.

**3. The trap: "How much was approved for the cafeteria renovation?"**

- **The correct behaviour:** nothing was said about a cafeteria, so every meeting should come back "no match".
- **Status at Gate 3: this currently FAILS.** meetings 001, 003 and 005 are no match, but meeting_002's "2.2 lakhs approved for phase 1 procurement" and meeting_004's "2.2 lakhs total spend" come back as if they answered the question (`docs/screenshots/04_ask_demo_cafeteria.png`).
- A fix to the answer prompt is waiting on Adithya's decision (`RECAP_TRACK_A_UI.md`). **Don't run this step until the fix is in and rechecked.**

**Avoid during the demo:** questions about who said what in meeting_003 or meeting_005. The pipeline's speaker-naming step swapped two people in each of those meetings (a known limitation, `results/track_a/GATE2_REPORT.md`). The app shows the pipeline's names.

## 3. If something goes wrong

| What you see | Fix |
|---|---|
| "The backend is not reachable", red "Backend: unreachable" | Terminal 2 isn't running; start the backend. |
| "Neo4j is not reachable", red "Neo4j: unreachable" | `docker start capstone-neo4j`, wait 15 s, click Retry. |
| "The graph is empty" | The backend is pointed at an empty database. Check that `NEO4J_URI` and `NEO4J_PASSWORD` are unset. |
| An Ask answer "could not be answered" | Gemini or the network failed; ask again. |
| `Port 5173 is in use` / `address already in use` | An old server is still running: `lsof -ti tcp:5173 \| xargs kill` (or port 8000). |

## 4. Shut down

Ctrl-C in terminals 2 and 3, then `docker stop capstone-neo4j`.
