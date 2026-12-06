# Meeting KG: panel demo

A 6 to 7 minute walk through the Track A app on the **demo copy** of the graph, with one live upload (meeting_006). Screenshots of every screen are in `docs/screenshots/final/`.

You need:

- The M2 with Docker Desktop (Docker's memory at 2 GB is enough).
- The `capstone-neo4j-demo` container (the demo copy) and the `~/capstone_dumps/neo4j_demo_ready_20261206.dump` file it resets from.
- An internet connection: Ask and the upload call Gemini 2.5 Flash-Lite with the key in `capstone_pipeline/.env`. Keep the phone hotspot ready.
- `demo/meeting_006_transcript.srt` (the live upload) and `demo/broken_transcript.txt` (the parse failure).

## 0. Two graphs, one at a time

| | Measured graph | Demo copy |
|---|---|---|
| Container | `capstone-neo4j` | `capstone-neo4j-demo` |
| Bolt / browser ports | 7687 / 7474 | 7688 / 7475 |
| What it holds | The frozen graph: 362 entities, 469 relations, `discussed` 31.3%. **The paper's numbers come only from here.** | The same graph with meetings 003 and 005 reprocessed with the right speaker names: 371 entities, 476 relations, `discussed` 33.8% (at demo-ready) |
| Header badge | "Graph: measured" | "Graph: demo copy" (styled differently; hover it for a note) |
| Used for | Paper numbers, frozen checks, real labelling | The panel demo and rehearsals; uploads; reset any time |

Rules:

- **Never run both containers at once** (8 GB Mac, and the backend would only ever talk to one).
- **Always stop the main container with `docker stop -t 60 capstone-neo4j`.** It was created with a 1 second stop timeout, so a plain `docker stop capstone-neo4j` kills Neo4j mid-shutdown (exit 137). Neo4j recovers, but `-t 60` lets it shut down cleanly.
- **`capstone-neo4j-demo` must be started by hand every time: `docker start capstone-neo4j-demo`.** It has no restart policy, so Docker Desktop never starts it for you. Its stop timeout is 60 s, so a plain `docker stop capstone-neo4j-demo` is safe.
- The backend picks the graph from one line in `capstone_pipeline/.env`: `TRACK_A_GRAPH=demo` means the demo copy; no such line means measured. It reads `.env` only when it starts, so restart the backend after changing it.
- Replacing one of the five frozen meetings is refused on the measured graph. Uploads are for the demo copy.

### Switch to the demo copy

```bash
docker stop -t 60 capstone-neo4j            # harmless if it isn't running
docker start capstone-neo4j-demo            # by hand, always
# in capstone_pipeline/.env, add the line:  TRACK_A_GRAPH=demo
# restart the backend (Ctrl-C in terminal 2, start it again)
```

The header badge now says "Graph: demo copy".

### Switch back to the measured graph

```bash
docker stop capstone-neo4j-demo
docker start capstone-neo4j
# in capstone_pipeline/.env, delete the TRACK_A_GRAPH=demo line
# restart the backend
cd ~/Desktop/capstone_project/capstone_pipeline
app/backend/venv/bin/python -m app.backend.scripts.export_frozen_stats --check
# -> "frozen stats hold: live graph matches graph_stats_frozen.json"
```

The badge says "Graph: measured". Do this before any real labelling session and before running the test suites: the backend suites assume the measured graph and fail on the demo copy.

## 1. Start on demo day (about 2 minutes)

Run each block in its own terminal, in this order.

```bash
# Terminal 1: Neo4j (the demo copy), then reset it
docker desktop start                        # or open -a Docker; wait until `docker info` answers
docker stop -t 60 capstone-neo4j            # only matters if it's running
docker start capstone-neo4j-demo            # by hand: no restart policy
cd ~/Desktop/capstone_project/capstone_pipeline
scripts/reset_demo_graph.sh                 # about 25 s; ends with "PASS: demo copy matches demo-ready"
```

Check that `capstone_pipeline/.env` has the line `TRACK_A_GRAPH=demo`.

If `docker start` (or even `docker version`) fails with `500 Internal Server Error ... check if the server supports the requested API version`, Docker Desktop is half-quit: its app is running but its Linux VM is not. Run `docker desktop restart`, then start the container again. Containers and volumes are not affected. If Docker Desktop also restarts the unrelated OpenTelemetry demo containers (`frontend-proxy`, `opensearch`, ...), stop them with `docker stop <names>`: they take about 2.3 GB.

```bash
# Terminal 2: backend (FastAPI, port 8000)
cd ~/Desktop/capstone_project/capstone_pipeline
TRACK_A_LABELS_FILE=/tmp/meetingkg_demo_labels.jsonl \
  app/backend/venv/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

`TRACK_A_LABELS_FILE` sends the demo's label clicks to a scratch file, so they never reach the real labels file (`results/track_a/triple_labels.jsonl`). `.env` sets a demo labels file too; the one on the command line wins. Never set `TRACK_A_NO_LLM` on this backend: Ask and uploads would refuse.

```bash
# Terminal 3: frontend (Vite, port 5173)
cd ~/Desktop/capstone_project/capstone_pipeline/app/frontend
npm ci          # first time on a machine only
npm run dev
```

Open **http://127.0.0.1:5173**. The header should read "Graph: demo copy" and "● Neo4j: connected", and Meetings should show 5 meetings, 371 entities, 476 relations.

**Warm-up:** ask the GPU question once before the panel arrives. The first transcript retrieval loads MiniLM (about 8 s), and later questions are faster. Don't diarize anything on demo day.

## 2. Reset the demo copy

```bash
cd ~/Desktop/capstone_project/capstone_pipeline
scripts/reset_demo_graph.sh
```

- Puts the demo copy back to **demo-ready**: 003 and 005 reprocessed, no meeting_006. Run it before every rehearsal, on Wednesday morning, and after any upload you want to undo.
- About 25 s. It checks the dump's sha256, restores it into `capstone-neo4j-demo`, then checks every count (371 / 476, `discussed` 161, 59 chunks, each meeting) and prints PASS or FAIL.
- It refuses while `capstone-neo4j` runs, and never touches the main container.
- The backend can stay up; reload the browser afterwards. The script also clears the backend's stale Neo4j connections.
- An uploaded meeting_006's folder (`results/track_a/meetings/demo/meeting_006/`) stays on disk after a reset, but the app hides it (it lists only meetings in the graph), and uploading 006 again overwrites it.

## 3. The demo path

### Meetings (30 s): `/`

- **Show:** 5 meetings, 371 entities, 476 relations. 003 and 005 are marked "Reprocessed": they were re-extracted with the right speaker names (see "Known limits" below). The other three are the measured meetings, unchanged.
- **Say:** the paper's numbers (362 / 469, `discussed` 31.3%) are the measured graph's. This is a copy, so a live upload can't touch them.

### Live upload: meeting_006 (90 s)

1. **Add a meeting**, switch to **Diarized transcript**, drop **`demo/meeting_006_transcript.srt`**. Use the `.srt`, not the `.txt`: only the `.srt` has real timings (the `.txt` gives made-up times, so the citations would show wrong timestamps).
2. **Meeting name** `meeting_006`. **Meeting date:** any date after 28 Feb 2026, e.g. **11/03/2026**. Don't leave it empty: an empty date leaves the touched entities' "last seen" empty. **Attendees:** Jayashree, Pavan, Meera, Ramesh. **Model:** Gemini 2.5 Flash-Lite (the default). Leave "Replace" off.
3. **Process.** Diarize is skipped; Parse takes under a second (43 speaker turns, 4 voices); one naming call proposes names.
4. **Confirm speakers.** The right mapping (from matching the transcript to the script, no LLM):

   | Voice | Who | A line to recognise them by |
   |---|---|---|
   | SPEAKER_0 | Ramesh | "The revised draft arrived on Tuesday." |
   | SPEAKER_1 | Jayashree | "Good morning. Pawan, Meera, Ramesh, thank you for joining." |
   | SPEAKER_2 | Meera | "Yes. Accounts released it yesterday." |
   | SPEAKER_3 | Pavan | "The purchase order went out on Monday." |

   If the proposal differs, or a warning shows ("named by elimination", "addresses X in its own lines"), fix it here. **That's the point of this step:** in the measured graph the naming model swapped two people in 003 and in 005, and when 003 and 005 were reprocessed it proposed the same swaps again; both times these warnings flagged the wrong voice.
5. **Extract and write** should take about 15 to 30 seconds (not run beforehand, by design: 003 took 41 s for 14 windows, and 006 has 4). The tracker shows each stage. If the network fails, the job fails with nothing written; upload again.
6. **Open meeting_006:** the transcript with the confirmed names, and its triples. It has no audio player (a transcript upload). Its label buttons are greyed out: uploaded meetings can't be labelled.

**The broken file (optional, 15 s):** upload `demo/broken_transcript.txt` (any name and attendee). It fails at **Parse**, before any LLM call, and nothing is written. The parser fails loudly instead of returning 0 turns.

One job runs at a time, including one waiting at Confirm speakers: cancel it from the tracker before uploading again.

### Meeting view (60 s): click `meeting_004`

- **Show:** the transcript on the left and the 104 extracted triples on the right.
- **Click** a triple, for example `Pavan, budget_for, Phase 1`. Its extraction window lights up in the transcript, and its source line ("…is now 95,000") is marked. That's the provenance: every triple points back to the window and the utterance it came from.
- **Click** a window chip (`w05`): the triples filter to that window. Click a turn to play the audio from there.
- **Labelling: use `meeting_002`**, a measured meeting. Uploaded and reprocessed meetings (006, 003, 005) can't be labelled. Type a name in Annotator, click **Correct** on one triple, then choose an error type and click **Wrong** on another. "In sample" marks the 30 triples in the fixed precision sample. The clicks go to the demo labels file.

### Graph (60 s): Graph tab

- **Point out:** "Hide discussed" is on by default. On the demo copy, 161 of the 476 edges are the broad `discussed` relation (on the measured graph, 147 of 469; the paper discusses it).
- **Find** `Applied Deep Learning`. The panel shows its meetings (001, 003, 004) and its edges. Shape is the entity type, and the ring marks the selection.
- **Click** "Show source transcript chunks". Each link opens the exact window in the meeting view.

### Ask (90 s): Ask tab

**1. "What GPU prices were mentioned across all meetings?"** (checked once on the demo copy, 6 s)

- **Expect:** "Answered from graph facts + cited transcript", 11 lines.
  - meeting_001: 75,000 per workstation, about 3 lakhs total.
  - meeting_002: 1.12 lakhs per machine, 4.5 lakhs for four, 2.2 lakhs for two, 2.2 lakhs approved for phase 1.
  - meeting_003: 2.2 lakhs approved for Phase 1 (Jayashree restating it; the measured graph's 003 had no match).
  - meeting_004: 1.12 lakhs then, 95,000 now; two machines 1.9 lakhs; planned 2.2 lakhs for phase 2; the 1.9 lakh purchase order.
  - meeting_005: **no match**, listed explicitly.
- **After the meeting_006 upload**, ask it again: 006 should add a line (two workstations at 95,000 each, 1.9 lakhs in total). Expected, not checked: 006 is never ingested before the demo. The transcript says "1.9 locks"; the answer normalised that spelling in 004 every time.
- **Point out:** every line links to the speaker and time it came from. Open the "Generated Cypher" block to show the graph query.
- **The story:** the graph alone missed the per-machine prices, because numbers don't become triples. Citing the chunks recovers them.

**2. "How did the decision on the Data Mining course change from meeting 3 to meeting 5?"**

- Not re-checked on the demo copy (003 and 005 were re-extracted). Ask it in Monday's click-through before using it; on the measured graph it gave 003's proposal and postponement and 005's merge with statistical learning.

**Avoid during the demo:**

- **Money questions about things the meetings never discussed** (e.g. "How much was approved for the cafeteria renovation?"). They return the GPU-lab budget figures as if they answered. A known limitation (`RECAP_TRACK_A_UI.md`); not part of this demo.

### Known limits on the demo copy

- **Speaker names in 003 and 005 are fixed here** (on the measured graph they're the pipeline's swapped names, a stated limitation). One line stays wrong: at 03:48 in 005, "60." reads as Priya. Diarization put that one word in Priya's voice; the script gives it to Jayashree, and a per-voice mapping can't fix a single utterance.
- 003 and 005 were re-extracted, so their triples differ from the measured graph's (133 and 96 relations, against 132 and 90).

## 4. If something goes wrong

| What you see | Fix |
|---|---|
| "The backend is not reachable", red "Backend: unreachable" | Terminal 2 isn't running; start the backend. |
| "Neo4j is not reachable", red "Neo4j: unreachable" | `docker start capstone-neo4j-demo` (by hand), wait 15 s, click Retry. |
| Badge says "measured" on demo day | `.env` lacks `TRACK_A_GRAPH=demo`, or the backend started before you added it. Stop the main container (`docker stop -t 60 capstone-neo4j`), start the demo one, add the line, restart the backend. |
| `reset_demo_graph.sh` says REFUSED: capstone-neo4j is running | `docker stop -t 60 capstone-neo4j`, run it again. |
| Upload refused: "another job is waiting" | A job waits at Confirm speakers. Cancel it from the tracker. |
| Upload refused: meeting_006 already exists | It was uploaded already. Reset the demo copy (section 2). |
| A job failed at Extract | Gemini or the network failed; nothing was written. Upload again. |
| `docker` commands fail with `500 Internal Server Error` | `docker desktop restart`, then start the container again. |
| "The graph is empty" | The backend is pointed at an empty database. Check that `NEO4J_URI` and `NEO4J_PASSWORD` are unset in the shell. |
| An Ask answer "could not be answered" | Gemini or the network failed; ask again. |
| `Port 5173 is in use` / `address already in use` | An old server is still running: `lsof -ti tcp:5173 \| xargs kill` (or port 8000). |

## 5. Shut down

Ctrl-C in terminals 2 and 3, then:

```bash
docker stop capstone-neo4j-demo     # 60 s stop timeout: a plain stop is safe
docker desktop stop                 # only if you want Docker Desktop off too
```

For the main container it's always `docker stop -t 60 capstone-neo4j` (see section 0). Quit Docker Desktop with `docker desktop stop`, not by killing processes, or the VM can die while the app keeps running (the 500 error above). Before any real labelling, switch back to the measured graph (section 0).
