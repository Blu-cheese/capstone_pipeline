# Track A UI, Gate 1 report

23 Nov 2026. Branch `track-a-ui` (at `e81fc9c`, same as `master`). Spec: `TRACK_A_UI_SPEC.md` §1, with the kickoff's audit overrides. No code changed. Nothing was written to Neo4j: every verification query ran in a READ session, and the one LLM-generated query (the GPU question) was a plain `MATCH`.

## 0. Neo4j verified, frozen, dumped

The DB matches on every number:

| Check | Expected | Live |
|---|---|---|
| `:Entity` | 362 | 362 |
| `:RELATION` | 469 | 469 |
| per meeting | 47 / 96 / 132 / 104 / 90 | 47 / 96 / 132 / 104 / 90 |
| `discussed` | 147/469 | 147/469 = 31.34% |
| `(?i)speaker.*` entities | 0 | 0 |
| `:Chunk` | 0 | 0 |
| entities in more than one meeting | 31 | 31 |
| structural checks (`benchmarks/report_graph.py`, live) | 8/8 | 8/8 |

- **Server:** container `capstone-neo4j`, image `neo4j:5`, Neo4j **5.26.24 Community**. That's 5.11 or later, and vector indexes are in Community; I didn't create one, since that's a write. Ports are 7474/7687, the data is on a named volume, the restart policy is `no`, and the password is in `PIPELINE_FIXES_AUG30.md`.
- **When the graph was written:** every edge has `ingested_at` between 2026-08-31 18:34 and 18:37. That's the Aug 31 rerun.
- **Dump:** `data/backups/neo4j_capstone_20261123.dump`, 664 KB, sha256 `942aacdfe0f1531e991a5c95f8368dd5a8543bfca085034c17d7428102041d4c`. The folder is gitignored. I tested the restore by loading it into a throwaway container: 362 / 469 / 147, 367 nodes and 878 relationships, identical to live. The throwaway container and volume were then removed. The dump isn't copied off this machine yet.
- **Frozen stats:** `results/track_a/graph_stats_frozen.json`. It has counts, the relation-type distribution, the `discussed` share per meeting and overall, entity types, the 8 checks and the exact Cypher. **It isn't committed yet.** The export script is in my scratchpad, and I'd move it to `app/backend/scripts/` so it's committed with the JSON.

Per-meeting `discussed` share: 12.8 / 32.3 / 36.4 / 30.8 / 33.3%.

## 1. Pipeline as a library

| Stage | In-memory call | What the backend needs |
|---|---|---|
| diarize | **No.** `whisper-diarization/diarize.py` runs argparse and its whole body at module level, in its own conda env (`whisper-diarization`, NeMo + faster-whisper). It writes `.txt` and `.srt` next to the audio. | A subprocess wrapper that calls the conda env's python with `--device cpu --no-stem` and reads the `.srt` back. It can't be imported. |
| parse | `parse_transcript(path)` takes a path, not a string | Nothing; uploads are saved to disk anyway |
| speaker naming | `resolve_speakers(transcript, model, roster)` is in-memory and makes one LLM call | It's called from `pipeline.main()`, **not** from `process_meeting()`, so a backend calling `process_meeting` alone would skip naming |
| window | `chunk_transcript(transcript, 15, 5)` is in-memory | Nothing |
| extract | `LLMExtractor.extract_meeting(windows, meeting_date)` is in-memory | It has no progress hook, so "window i of n" needs a callback parameter |
| resolve | `EntityResolver(roster_names).resolve_triples(triples)` is in-memory | It doesn't record its alias decisions (see point 5) |
| write | `KnowledgeGraph(...).connect()`, then `insert_triples(triples, meeting_id, meeting_date)` | Nothing for triples; chunk writing is new |

The thin layer I'd add is one shared function, `run_meeting(transcript, ..., on_progress)`. It would do what `main()` does today: naming, then `process_meeting`, then saving the triples JSON. `main()` and the backend would both call it, so there's no copy. On the query side, `query.ask()` returns only the answer string; the Cypher and rows are printed only with `--verbose`. The same treatment applies: `ask()` returns a structured result, and the CLI prints from it.

## 2. The parser failure

**The original `Speaker N:` bug can't be reproduced on current code: it was fixed on Aug 30 in `4ba3657`.**

- **Before the fix:** the parser only had the legacy regex, `SPEAKER 00 (0:00:01 - 0:00:05): text`. The minimal failing input was:
  ```
  Speaker 0: Good morning.
  Speaker 1: Morning, ma'am.
  ```
  It returned 0 utterances with no exception, the pipeline printed "No triples found", and it exited 0.
- **Now:** both layouts parse, a `.srt` sibling is preferred, and zero utterances raises `ValueError`.
- **Real transcripts:** all 5 parse to 89 / 110 / 143 / 123 / 134 utterances from the `.srt`, with 4 speakers each.

**Silent failures that still exist on current code.** These are minimal inputs, run through the real `parse_transcript`:

| Input | Result | Failure type |
|---|---|---|
| `.srt` with no speaker labels (`Good morning, everyone.`) | 2 utterances, all `UNKNOWN` | wrong speakers |
| `.srt` with `Speaker  0: Good morning.` (two spaces) | all `UNKNOWN`, label left in the text | wrong speakers |
| `.txt`: `Speaker 0: Good morning.` / `Jayashree: Ramesh, start with the syllabus.` / `Ramesh: Sure, ma'am.` | 1 utterance holding all three lines | one giant utterance |
| `.srt` with no blank lines between blocks | 1 utterance with the next blocks' indexes and timestamps glued into its text | one giant utterance |
| `.txt` mixing one legacy line with `Speaker N:` lines | only the legacy line survives; the rest are dropped | silent loss |
| `.txt` with no labels at all | raises `ValueError` | loud (correct) |

- **Why nothing errors:** the only guard is "zero utterances". An unlabelled SRT block becomes `UNKNOWN` by design (`transcript_parser.py:197`). Lines that don't match in the `.txt` path are appended to the previous turn, and if any legacy line matched, the `Speaker N:` lines are never looked at.
- **The §2.1 checks catch all five:** at least 2 speakers, at least 90% of lines parsed, and a maximum utterance length.
- **ID inconsistency:** the `.srt` path makes `SPEAKER_0` and the `.txt` path makes `SPEAKER_00` for the same person. Since we always use the `.srt`, the speaker maps are keyed on `SPEAKER_0`.

## 3. Graph schema

- **`:Entity` (362).**
  - Properties: `name` (UNIQUE constraint, the only index besides the lookups), `type`, `first_seen`, `last_seen` (meeting dates), `first_meeting`, `last_meeting`, and `resolved_date` (47 nodes).
  - Each node also has a second label equal to its type.
  - **22 entities have two type labels**, because the writer adds a label for every mention's type while `e.type` keeps the first one (TOPIC label 181 vs `type = 'TOPIC'` 172). The Graph screen must filter on `e.type`, not on labels.
- **`:RELATION` (469).**
  - Properties: `type` (19 of the 20 taxonomy types appear; `heads` never does), `confidence`, `source_meeting`, `meeting_date`, `stated_at`, `utterance_time`, `ingested_at`.
  - **A triple's meeting is `r.source_meeting`**, plus `r.meeting_date`.
- **Not created by any code: 5 `:Meeting` nodes `{id, name, date}` and 409 `APPEARS_IN` edges (Entity to Meeting, no properties).** A `git log -S` search of both repos finds nothing. 409 is exactly the number of distinct (entity, meeting) pairs in `RELATION`, so this was a hand-run Browser step. It's outside the paper numbers, and I'd leave it alone.
- **Provenance proposal.** Triples are relationships, so they can't take an edge to a chunk.
  - `:Chunk {chunk_id: "meeting_003:w07", meeting_id, window_index, speakers (names), speaker_ids, start_ts, end_ts, text, embedding}`, with UNIQUE on `chunk_id` and a vector index on `embedding` (384, cosine).
  - `text` is the window rendered with names, so it's byte-identical to the saved `window_text`.
  - `r.chunk_ids` is a list property on each `RELATION`.
  - `(:Entity)-[:MENTIONED_IN]->(:Chunk)` comes from the triples: an entity is linked to a chunk when it's an endpoint of a triple citing that chunk. No string matching.
  - Per-meeting metadata the UI needs (duration, speaker map, model) goes in a JSON file, not on the `:Meeting` nodes, since their origin is unknown.
  - Adding `r.chunk_ids` doesn't change any frozen count, and the stats assertion excludes `:Chunk`, `MENTIONED_IN`, `:Meeting` and `APPEARS_IN`.

## 4. Query path and the GPU question

- **Cypher generation:** `generate_cypher` sends the question plus `GRAPH_SCHEMA`, which is built from the extractor's own type lists, with 15 rules and 7 examples. It strips any code fences.
- **Retries:** at most 3 attempts. A DB error goes to `repair_cypher` (the LLM fixes it from the error message). Zero rows go to `broaden_cypher` (the LLM widens the query). Rows are capped at 200.
- **The summariser (`generate_answer`) sees only the question and the JSON rows**, plus a truncation note when the cap is hit. It gets no transcript text.
- **Default models:** the spec says they differ, but **they no longer do.**
  - `pipeline.py --llm-model` defaults to `$LLM_MODEL` or `DEFAULT_MODEL`.
  - `query.call_llm` and `speaker_naming._call_api` use the same chain.
  - `.env` sets `LLM_MODEL=gemini-2.5-flash-lite`, which is also `DEFAULT_MODEL`, so all three use Flash-Lite. The "defaults differ" gotcha in `CAPSTONE_CONTEXT.md` is out of date.
- **Safety gap:** `run_cypher` uses a write-capable session, so a bad generation could change the frozen graph. The backend should run generated Cypher in a read transaction.

**GPU run.** Command: `query.py "What GPU prices were mentioned across all meetings?" --verbose --llm-model gemini-2.5-flash-lite`. It made 2 Gemini calls and needed no retries. Generated Cypher:

```cypher
MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'gpu' OR toLower(b.name) CONTAINS 'gpu' OR toLower(a.name) CONTAINS 'price' OR toLower(b.name) CONTAINS 'price' OR toLower(a.name) CONTAINS 'cost' OR toLower(b.name) CONTAINS 'cost' OR toLower(a.name) CONTAINS 'lakh' OR toLower(b.name) CONTAINS 'lakh' OR toLower(a.name) CONTAINS 'rupee' OR toLower(b.name) CONTAINS 'rupee' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200
```

Rows (20):

| meeting | entity | relation | related_to |
|---|---|---|---|
| 001 | Pavan | assigned_to | AI lab 2 GPU upgrade |
| 001 | AI lab 2 GPU upgrade | budget_for | 300000 |
| 001 | AI lab 2 GPU upgrade | deadline_for | Approval |
| 002 | GPU prices | discussed | Lab upgrade |
| 002 | Pavan | discussed | GPU prices |
| 002 | Pavan | proposed | Buy two now at 2.2 lakhs, two more next quarter |
| 002 | Jayashree | approved | 2.2 lakhs for phase 1 procurement |
| 003 | Jayashree | discussed | GPUs |
| 003 | Jayashree | assigned_to | GPUs for fine-tuning experiments |
| 003 | NVIDIA | proposed | GPU computing workshops |
| 003 | NVIDIA | discussed | GPU computing workshops |
| 004 | Lab phase two | budget_for | 2.2 lakhs |
| 004 | 2.2 lakhs | approved | Lab phase two |
| 004 | 18,000 rupees | budget_for | Dedicated line |
| 004 | Pavan | discussed | GPU prices |
| 004 | Pavan | discussed | GPU machine cost |
| 004 | Meera | discussed | API credits cost |
| 004 | Jayashree | assigned_to | Purchase order for 1.9 lakhs |
| 005 | NVIDIA | proposed | three-day GPU computing workshop |
| 005 | three-day GPU computing workshop | budget_for | final year and postgraduate students |

Answer:

> In meeting_002, Pavan proposed buying two GPUs at 2.2 lakhs, with two more to be purchased the following quarter. Jayashree approved 2.2 lakhs for phase 1 procurement in the same meeting. In meeting_004, Pavan again discussed GPU prices and GPU machine costs. Also in meeting_004, 2.2 lakhs was approved for Lab phase two, and Jayashree was assigned a purchase order for 1.9 lakhs.

What the transcripts actually say:

| Meeting | Said | In graph? | In answer? |
|---|---|---|---|
| 001 | "about 3 lakhs total for the upgrade" | yes, as `300000`, reached through `gpu` only (`lakh` misses it) | **no**, the row was there and dropped |
| 002 | "1.12 Lakhs per machine"; "four machines, 4.5 lakhs"; 2.2 lakhs approved | 2.2 lakhs only | 2.2 lakhs only |
| 003 | "2.2 lakhs approved for Phase 1" (restated) | no | no |
| 004 | "prices have come down"; "1.12 locks in December is now 95,000"; "two machines come to 1.9 locks"; "planned 2.2 locks again" | 1.9 lakhs PO; "2.2 lakhs approved Lab phase two" | yes, but "approved" is wrong: the speaker said *planned* (an extraction error, not the answer's) |
| 005 | NVIDIA workshop, "no cost to us" | no price | correctly left out |

This confirms the spec's diagnosis. Per-unit prices never become triples, and the answer step only sees triples. Note also that ASR wrote "lakhs" as **"locks"** in meeting_004, so any keyword matching on `lakh` misses those lines. That's an argument for embedding retrieval, and for including that case in the held-out questions.

## 5. Per-window outputs

Windows and per-window triples are **not saved as files, but both can be rebuilt exactly**, so the stop condition doesn't apply:

- **Windows:** `chunk_transcript` on `test_data/processed/meeting_00N.srt` (byte-identical to the `whisper-diarization` copies), size 15, overlap 5, gives **59 windows** (9 / 11 / 14 / 12 / 13).
- **Exact match:** rendering the rebuilt windows with the speaker map reproduces every triple's saved `window_text` byte for byte, **469 / 469**. Every triple's `utterance_time` falls inside its window. One window, meeting_001 w8, has no triples, which matches `coverage.json` ("1 empty").
- **DB to files:** the 469 live edges join 1:1 to the 469 file triples on (subject, relation, object, meeting, utterance_time), with no duplicates on either side. So each edge's `chunk_ids` is fully determined, and the backfill needs **no re-extraction**.
- **One window per triple:** on the frozen meetings, `chunk_ids` will hold a single window. `resolve_triples` kept only the first copy of a fact repeated across overlapping windows (508 raw triples became 469), and the raw triples weren't saved. New meetings can record every window.

**Speaker maps, derived from the triples' `window_text` (no LLM call).** There are 0 conflicts and every name is on the roster:

| Meeting | SPEAKER_0 | SPEAKER_1 | SPEAKER_2 | SPEAKER_3 |
|---|---|---|---|---|
| 001 | Jayashree | Pavan | Ramesh | Meera |
| 002 | Jayashree | Pavan | Ramesh | Meera |
| 003 | Jayashree | Kumar | Priya | Keshavan |
| 004 | Ramesh | Jayashree | Meera | Pavan |
| 005 | Priya | Keshavan | Jayashree | Kumar |

Not saved yet. They'll be written once, at go-ahead.

**Can't be recovered: entity aliases.** `EntityResolver.aliases` only exists in memory during a run, and the raw pre-resolution names were never saved. So the "Merged aliases" field in `GET /entities` can't be filled for the frozen 5 meetings without re-extracting, and re-extracting isn't allowed. I propose showing "not recorded" for those meetings, and having new meetings save their resolver decisions.

## 6. Machine budget (8 GB M2)

| Component | Peak | Source |
|---|---|---|
| Docker VM ceiling | 4.0 GB | `docker info` |
| Neo4j | 0.47 GB idle. Heap auto-sized (JVM default, up to about 1 GB); page cache 512M set in conf | measured |
| **OpenTelemetry demo stack** (unrelated project; ~19 containers restarted automatically when Docker started) | **2.3 GB** | measured |
| Backend: torch + MiniLM loaded, encoding all 58 non-empty windows | 0.52 GB (8.3 s including load) | measured |
| whisper-diarization: `medium.en` int8 on CPU + NeMo MSDD, `--no-stem` | about 2.5–4 GB | estimate, not run |
| Vite dev server | about 0.2–0.3 GB | estimate |
| Ollama `llama3.1:8b` (pulled, server off) | about 5 GB or more | estimate |
| macOS + VS Code + browser | about 3 GB | estimate; 33% free right now with the OTel stack up |

Proposed limits:

1. **Stop the OTel stack** for Track A work. I tried and auto mode refused, so this is your call.
2. **Recreate `capstone-neo4j` with a 512m heap and a 256M page cache.** It uses the same volume; the store is tiny (the dump is 664 KB). You could then lower Docker's VM to 2 GB.
3. **One job at a time**, which the spec already says, with diarization as a subprocess that never runs during the demo. The demo uses the frozen 5 meetings.
4. MiniLM loaded once, lazily, in the backend process.
5. **Ollama can't run alongside the rest on 8 GB.** Keep it in the picker only as an option that runs alone, or drop it. Wiring it also needs `OPENAI_BASE_URL=http://localhost:11434/v1`, because `default_base_url()` sends any non-Gemini model name to api.openai.com. Strict `json_schema` support on Ollama's OpenAI-compatible endpoint is untested.

Backend packages: FastAPI, uvicorn, pydantic and python-multipart are **not installed** in the venv. Node 26.7 is installed.

## 7. Wireframe check

- **Expected speakers:** not supported, so **drop the field.** `diarize.py` has no speaker-count flag. MSDD hardcodes `num_speakers=None` and `max_speakers=8` with `oracle_num_speakers=False`, and Sortformer has a hard maximum of 4 speakers. Supporting it would mean editing the upstream clone.
- **Audio play button:** cheap. The 5 MP3s exist (`whisper-diarization/meeting_00N.mp3`, gitignored, local only), and the SRT timestamps are real audio times. A file route plus seeking to `start_ts` would do it. It's still optional.
- **Mode parameter on `/ask`:** not supported today. `ask()` has no mode, and there is no retrieval path at all. It's a small parameter once §2.4 exists; I'd keep it as the debug override.

## Decisions needed

1. Commit `results/track_a/graph_stats_frozen.json` and its export script on `track-a-ui`?
2. Stop the OTel containers, and recreate Neo4j with memory caps?
3. Backend packages: add them to the shared venv (additive only, with `pip freeze` recorded before and after) or use a separate venv for `app/backend`?
4. Keep Ollama in the model picker?
5. "Merged aliases" for the frozen 5 meetings: show "not recorded"?
6. Drop the "Expected speakers" field?

## Side effects of this gate

- Docker Desktop is running, with `capstone-neo4j` up and the OTel stack up.
- The dump is in `data/backups/`.
- Untracked files: `results/track_a/graph_stats_frozen.json` and this report.
- 2 Gemini calls for the GPU question.
