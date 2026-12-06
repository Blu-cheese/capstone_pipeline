# UI build log (TRACK_A_UI_FINAL.md, run 1)

Branch `ui-complete`, cut from tag `demo-safe-dec6`. One entry per phase: status, commits, findings, anything blocked. Decisions taken without asking are marked **Decision**.

## Phase 0: permissions (2026-12-06)

Adithya said go, with these changes, which bind the whole run:

1. The dump runs `neo4j-admin` with the exact image `capstone-neo4j` uses, with no image pulls.
2. The Neo4j password is never passed on a command line; it is read from `.env` or the environment, for `report_graph.py` and everything else.
3. On the :8001 backend, speakers are never confirmed on any job. A test upload that gets past parse is cancelled. Nothing reaches extraction in run 1.
4. Only the listed command patterns go into `.claude/settings.local.json` (docs repo, gitignored by its `.gitignore` line 52). No catch-alls.
5. Phase 0 decisions 1 to 5 approved:
   1. Adithya's backend on :8000 (pid 29766, `demo-fixes` code since Dec 4) stays untouched; the `ui-complete` backend runs on :8001, with Vite pointed at it through `API_TARGET`.
   2. Neo4j is offline for about a minute for the dump.
   3. Job tests use a fake graph writer, not a throwaway Neo4j.
   4. The Ask screenshot is served from the saved real response `gpu_answer_now.json` by Playwright, so no Gemini call.
   5. Llama is listed "local, slow" but disabled unless the Ollama server answers.
6. If memory pressure turns red during a build, screenshot or test run, wait for it to clear before the next heavy step, and log it.

Permissions: the patterns were added to the existing `.claude/settings.local.json`; its eight August entries were left as they were (one of them is `Bash(git push *)`; nothing in this run pushes). `kill <pid>` and `python3 -c` were left out of the allowlist because they have no narrow form. `memory_pressure` and `sysctl -n kern.memorystatus_vm_pressure_level` were added for item 6.

## Phase 1: safety net (2026-12-06), done

1. `track-a-ui` fast-forwarded `83786c1..63b1588` (no merge commit). Tag **`demo-safe-dec6` = `63b1588`**. It holds the run 0 baseline (`a1b65e4`) and the plan (`040128f`, `63b1588`).
2. **Dump: `/Users/adithyashetty/capstone_dumps/neo4j_measured_20261206.dump`**, 1,092,235 bytes, sha256 `13c785237013f392ed589ad53b3084b860faa919639476d4559a76e22e364f99`. Outside both repos.
   - Procedure (Neo4j 5 Community dumps offline only): `docker stop -t 60 capstone-neo4j` (exit 0, clean); `docker run --rm --pull never --volumes-from capstone-neo4j -v ~/capstone_dumps:/backups <image> neo4j-admin database dump neo4j --to-path=/backups` ("Dump completed successfully", 44 files); `docker start capstone-neo4j` (reachable after about 8 s).
   - Image: `Config.Image` is `neo4j:5`; the dump ran by image ID `sha256:f66304b9511c60d33555a2c451f88e03d82d1ebc893f32d84c98a6b326096435`, which is both the container's image and what the local `neo4j:5` tag points at.
   - Counts before and after, by a read-only query (READ session, password from `app.backend.config` in-process): entities 362, relations 469, chunks 59, `MENTIONED_IN` 589, relations per meeting 47 / 96 / 132 / 104 / 90. Identical.
   - This dump has the chunks, the vector index and `MENTIONED_IN`; the Nov 23 dump in `data/backups/` predates them.
3. Branch `ui-complete` created from `demo-safe-dec6`.

**Findings**

- **The password went on a command line.** `app/backend/stats.py` runs `report_graph.py` with `--neo4j-password <password>` in its argv, so every `export_frozen_stats --check` (three today, before this run) exposed it in the process list. Fixed first thing in Phase 2; until then the frozen check is not run and counts come from the read-only query above.
- **The :8000 backend's files change under it.** It runs `demo-fixes` code loaded in memory and won't reload (no `--reload`). If it is restarted while `ui-complete` is checked out, it will run `ui-complete` code.
- Memory pressure level 1 (normal) at the start of Phase 1.

## Phase 2: guard the frozen numbers (2026-12-06), done

Commit: see below (one commit for the phase). All items have tests; all existing suites pass.

1. **Frozen stats scoped to the 5 meetings.** `stats.py`: the 8 relation queries filter `r.source_meeting IN $f`, the 5 entity queries `e.first_meeting IN $f` (`version`, `other_labels`, `other_rel_types` untouched). `benchmarks/report_graph.py` reads only `MEETINGS` (in a READ session) and builds the roster check from those 5 rosters only. `export_frozen_stats --check`: 362 / 469, 8/8, per meeting 47 / 96 / 132 / 104 / 90, holds. Live proof of the filter (read-only): leaving meeting_005 out of `$f` drops relations to 379 and entities by exactly those first seen in 005, other meetings unchanged; `report_graph.load_neo4j` gives 469 and 379 the same way.
2. **Own output path.** `config.MEETINGS_DIR = results/track_a/meetings/`; `guards.check_output_path` refuses `output/`, `test_data/processed/`, `data/rosters.json`, `data/meeting_dates.json`, `speaker_maps.json` and `graph_stats_frozen.json`. `pipeline.py --output-dir` now defaults to `results/track_a/cli_runs/<UTC time>/` (gitignored) and refuses `output/`.
3. **pipeline.py fails loudly without Neo4j.** The silent flat-file fallback is gone: `Neo4jUnavailable` (a `SystemExit`) names the URI and the fix and exits non-zero before anything is written. A flat-file run must be asked for with `--no-neo4j`.
4. **No Priya fallback voice.** `generate_audio.py`: `DEFAULT_VOICE` removed; `voice_for()` raises `UnknownCharacterError`; `check_voices()` runs over the whole script before any TTS call, names every unknown character at once and also refuses two characters sharing a voice. Scripts 01 to 05 pass.
5. **Speaker warnings** (`preprocessing/speaker_naming.py`): `infer_speaker_names(sources=...)` records "model" or "elimination" per label (bookkeeping only; tested identical mapping with and without); `speaker_warnings()` flags `named_by_elimination` and `named_after_addressee` (the voice addresses its own proposed name, matched by letters or Soundex, so "Jai Sri" / "Jaishree" match Jayashree). `resolve_speakers(info=..., apply=False)` returns the proposal without renaming, for the confirm step. On the real transcripts with the frozen maps: 001, 002, 004 give no warnings; 003's chair (named Kumar) and 005's chair (named Jayashree) are flagged for addressing that name, and the elimination labels are flagged.
6. **Live graph name and replace guard.** `config.GRAPH_NAME` is "measured" by default; `TRACK_A_GRAPH=demo` in `.env` gives "demo copy" on `bolt://localhost:7688` (`NEO4J_URI` still overrides). `config.is_measured_graph()` is true unless the name is "demo copy" **and** the port is not 7687. `guards.check_meeting_write` refuses a frozen id on the measured graph even with replace, needs replace for any existing id, and checks the id's shape.

**Also (Adithya's Phase 0 item 2):** the password no longer goes on any command line. `stats._structural_checks` passes `NEO4J_URI/USER/PASSWORD` to `report_graph.py` in its environment; `report_graph.py` and `pipeline.py` default their connection options from the environment / `.env` (`--neo4j-password` still works but is hidden from `--help`). `config.py` now calls `load_env()` itself.

**Decisions**

- **Decision:** two extra CLI guards in the same spirit: against the measured URI (bolt 7687), `pipeline.py` refuses `--clear-graph` and refuses to write any frozen meeting id (checked again after parsing, since the id can come from the file name).
- **Decision:** the demo profile (`TRACK_A_GRAPH=demo` -> "demo copy", bolt 7688) is added now, because item 6 needs both names. Run 2 still creates the container and checks it.
- **Decision:** `test_ask.test_live_generated_write_is_rejected` is skipped in this run, as the Dec 4 autorun did: it sends a real `CREATE` to Neo4j. The other 11 functions ran (46 checks). Run 3 adds the pre-check that stops write clauses before they reach Neo4j.

**Tests** (one suite at a time)

| Suite | Result |
|---|---|
| backend `test_parser_checks` | 39 passed |
| backend `test_frozen_stats` | 16 passed |
| backend `test_guards` (new) | 61 passed |
| backend `test_ask` (11 of 12 functions) | 46 passed |
| backend `test_labels` | 29 passed |
| backend `test_api` | 25 passed |
| `tests/test_track_a_guards` (new) | 53 passed |
| `tests/test_parsers`, `test_pipeline_fixes`, `test_labeller`, `test_harness`, `test_conditions`, `test_final_packet`, `test_fkd` | 39, 87, 59, 16, 116, 120, 59 passed |

Label files unchanged (sha256 `d5615186…938e` for both). Memory pressure stayed at level 2 (yellow) through the suites, never red. No LLM call was made (the naming tests swap `_call_api` for a fake).

## Phase 3: backend (2026-12-06), done

1. **python-multipart 0.0.20** in the backend venv, pinned in `requirements.txt` and `requirements.lock.txt` (the lock matches `pip freeze`). **`run_meeting`** (Gate 1's design) in `pipeline.py`: naming (or a confirmed speaker map), `process_meeting`, save the triples JSON. The CLI's `main()` and the upload job both call it. `process_meeting` gained `on_progress` and `graph=None` (stop after resolution); `extract_meeting` gained `on_window(done, total, n)`. **CLI output is byte-identical** to the tag's under a fixed `PYTHONHASHSEED` (mock extractor, meetings 001 and 004, triples JSON and stdout, seeds 0 and 1).
2. **`POST /meetings`** (multipart: file, meeting_id, kind audio/transcript, model, date, attendees, replace) returns 202 and a job. One job at a time: 409 `busy` while one runs or waits. Date and model are stored in the meeting's `meeting.json`.
3. **Stages** diarize (skipped for a transcript), parse, confirm_speakers, extract (window i of n), resolve, write; each with status, counter, start/finish, elapsed, warnings, error. `GET /jobs/{id}`, `GET /jobs/current`. Job state in `results/track_a/jobs/<id>/job.json` (gitignored); a job active when the backend stops is reloaded as failed.
4. **Confirm speakers.** One naming call (`resolve_speakers(apply=False)`, Flash-Lite) proposes names from the attendee list only. Per voice: label, turn count, two sample lines with timestamps, proposed name, its source (model / elimination), its warnings; plus a "fewer voices than attendees" warning. `POST /jobs/{id}/speakers` needs a choice for every voice, attendees only, each at most once, or `__not_attendee__` (400 `attendee_twice` otherwise, and the job keeps waiting). `POST /jobs/{id}/cancel` works while waiting and between extraction windows, not during the write.
5. **Nothing is written before the write stage, and the write is one transaction** (`ingest.write_meeting`): delete the old meeting when replacing (demo copy only, guard rechecked), each triple with the CLI's own statement (`KnowledgeGraph.triple_statement`, factored out of `insert_triples`), the `:Chunk` nodes with MiniLM embeddings, `r.chunk_ids`, `MENTIONED_IN`, then count checks; any failure rolls the whole meeting back. The folder (`results/track_a/meetings/<graph>/<id>/`) is copied from a staging dir after the commit, `meeting.json` last. A `ParseError` stops the job at parse and keeps its `to_dict()`.
6. **Models** (`config.MODELS`, `GET /models`): Gemini 2.5 Flash-Lite (default, unchanged); **`gemini-3.8-flash`**, the id in `labeling/label_corpus.py` TEACHERS and `results/teacher_caches/gemini-3.8-flash_*`, sent with the labeller's `thinking_level: low` and `max_tokens` 4000 (thinking counts against it); Llama 3.1 8B "local, slow". **Llama:** `llama3.1:8b` is downloaded (`~/.ollama` manifest) but the Ollama server isn't running, so `ollama list` fails; per decision 5 it is listed, greyed out with the reason, and refused by `POST /meetings` unless the server answers.
7. **`/ask` mode**: `auto` (default, unchanged), `graph` (Cypher only), `transcript` (retrieval only); the old names `cypher` / `retrieval` still work. `mode` reports what ran, `mode_requested` echoes the request.
8. **`/health`** returns `graph_name`.
9. **Ask feedback**: `POST /ask/feedback` appends to `results/track_a/ask_feedback.jsonl` (its own file, gitignored), never mixed with QA results.
10. **Hybrid retrieval is fully wired**, no gap: 59 chunks with 384-dim MiniLM vectors, vector index `chunk_embedding` ONLINE, every edge has `chunk_ids` (test_frozen_stats); `retrieval.retrieve` ranks all chunks then takes the top 5 per meeting above the 0.30 floor, with `best_similarity` for every meeting; `ask.py` lists each no-match meeting with a reason. New meetings get their chunks, vectors and `MENTIONED_IN` in the write transaction, so retrieval covers them with no change.

**Read side for new meetings (registry).** `meetings.py` reads a meeting from its folder when it has a `meeting.json`, else from the frozen files; the list of meetings is what the live graph holds (5 s cache; the frozen 5 if Neo4j is down). Folders are per graph (`measured` / `demo`), so a meeting reprocessed on the demo copy never shows while the measured graph is live. On the measured graph today the registry reproduces the frozen data exactly (5 meetings, 469/469 triples joined to window and utterance).

**Decisions**

- **Decision:** speaker naming always uses Flash-Lite (the frozen naming model), whichever model extracts.
- **Decision:** a folder meeting's triple ids use `n` (`meeting_006:n012`), so they can never be mistaken for a frozen, labelled triple; labels (`POST /labels`, the sample) resolve frozen triples only (`frozen_triple_by_id`). The Meeting view will grey out the label buttons for non-frozen meetings.
- **Decision:** the resolver is seeded with every existing entity name, so a lone new meeting merges onto the graph's names; its alias decisions are saved (`aliases.json`) for the node panel.
- **Decision:** when a triple has no `window_text` (the mock extractor doesn't set it), it joins to the first window holding its utterance. Frozen triples all join by text, unchanged.
- **Decision:** `test_api`'s summary check now compares the four numbers it is about (5 / 362 / 469 / 7), since the summary gained `discussed` and `discussed_share`.

**Finding:** `MockLLMExtractor` reads `window.speaker_ids` in set order, so its triples vary with `PYTHONHASHSEED`. Pre-existing; not touched.

**Tests:** new `app/backend/tests/test_jobs.py`, 90 checks, all fakes (naming, diarizer, MockLLMExtractor, embedder, graph writer), jobs and folders in a temp dir: a full transcript job, a job that fails at parse (no naming call, no extractor, no write), pause and resume, rejected mappings (attendee twice, missing voice, unknown name), cancel while waiting and during extraction, the replace guard (all 5 frozen ids refused on measured; existing id needs replace), upload validation, an audio job through the fake diarizer, restart recovery, models / health / options, the Flash request body (captured, no network), each `/ask` mode, feedback, and the shared triple statement.

## Phase 4: frontend (2026-12-06), done

Screen by screen against section 3; screenshots of every screen and state in `docs/screenshots/final/` (13 PNGs, 1280 px). Typecheck and build pass (the build goes to a scratch folder; the only warning is the existing chunk-size one).

- **Header** (all screens): a badge naming the live graph from `/health` ("Graph: measured", amber for "demo copy"), next to the Neo4j indicator. Backend down and Neo4j down now show a banner under the header (naming `localhost:8000`, retrying every 10 s, Retry button) and **the page keeps what it last loaded**; the full-page state panel is only used when nothing has loaded yet.
- **Meetings** (`01_meetings`, `01b_…_extracting`, `01c_…_waiting`): Audio / Diarized transcript switch that changes the drop zone; drop zone (drag or click); meeting name; date; attendee chips (Enter or comma adds, × removes); model list from `/models` (Llama greyed out with its reason); replace checkbox; Process. Live tracker polls `GET /jobs/{id}` every 2 s: the 6 stages with status, counter ("window 7 of 14", turns and voices), elapsed time, "Review now" while paused, warnings, ParseError details, "Nothing was written to the graph." on failure, Cancel job. Right column: search, stat cards (meetings, entities, relations, `discussed` share), the measured-graph line, the table with a Model column and status chips (In graph, Reprocessed, Waiting for you, Processing, Failed).
- **Confirm speakers** (`02_confirm_speakers`, new, `/jobs/:id/speakers`): one card per voice with turn count, two sample lines and timestamps, warnings ("Named by elimination", "Named after someone they address" with the quoted line), an attendee dropdown plus "Not an attendee" preset to the proposal, and where the proposal came from. An attendee chosen twice is flagged on the card and blocks "Confirm and extract"; the server rejects it too. Cancel job.
- **Meeting view** (`03_meeting`): the meeting's own model and source ("Reprocessed" / "Uploaded" chip); the demo-labels banner ("Demo mode: clicks go to the demo labels file. The 30 measured labels are locked.") while `.env` points labels at `demo_labels.jsonl`; "In sample" chips; Correct / Wrong / Unsure and the error type disabled, with a note, for meetings that aren't one of the 5 measured ones.
- **Graph** (`04_graph`): the meeting filter lists the live graph's meetings (was the hard-coded 5); hide `discussed` on by default with the hidden count; node panel unchanged (aliases, meetings, edges, Ask about, source chunks).
- **Ask** (`05_ask`): scope lists the live graph's meetings; "Mode (debug)" = Auto / Graph only / Transcript only, wired to `/ask`; mode badge; per-meeting lines with citation chips; "No match in …" with reasons; collapsible Generated Cypher; "Was this answer useful? Yes / No" to `/ask/feedback`; side panel of retrieved chunks with similarity.
- **States**: `06a` backend down (page kept), `06b` Neo4j down (page kept), `06c` empty graph, `06d` the 500-node cap notice, `06e` Ask with nothing found ("No answer in these meetings … Nothing is made up"), `06f` job failed at parse.

**The broken transcript, through the UI:** `demo/broken_transcript.txt` uploaded as `broken_demo` on the :8001 backend failed at Parse ("only 2 of 3 lines (67%) parsed as a labelled speaker turn, need at least 90%"); Confirm speakers, Extract, Resolve and Write show "not run"; `nothing_written` true; no LLM call (backend log has none, and see below). It was the only upload of the run.

**How the screenshots were taken, without LLM calls**

- **:8001 backend** (`ui-complete` code, measured graph read-only) started with **`TRACK_A_NO_LLM=1`**, a new switch (`config.llm_guard`) that makes the naming call, the extractor and `/ask`'s Cypher and answer calls refuse. Checked: all four raise `LLMDisabled`. Adithya's :8000 backend was not touched.
- Vite on :5173 with `API_TARGET=http://127.0.0.1:8001` (it listens on `[::1]`, so the script uses `localhost`).
- `app/frontend/scripts/screenshot_final.mjs` (new; the old `screenshot.mjs` is unchanged). The Ask answer is the saved real response `results/track_a/gpu_answer_now.json` served by Playwright (decision 4). The waiting and extracting jobs are JSON the real `jobs.Runner` produced with fakes, on meeting_003's transcript with its frozen (swapped) map and the real `speaker_warnings`, so the Confirm screen shows the case it exists for. Empty graph, cap notice, Neo4j down and nothing-found are served responses; backend down aborts `/api`.

**Decisions**

- **Decision:** the elimination warning's text no longer repeats its title.
- **Decision:** once speakers are confirmed, the tracker stops showing the naming warnings (they were about the proposal, which a person has now checked).
- **Decision:** the table shows short model names ("Flash-Lite", "3.8 Flash"), full id on hover, so the Status column fits at 1280 px.
- **Decision:** the first screenshot run hit a stopped Vite and left `*_FAILED.png` files; they were my own outputs from this run and were moved to the scratchpad, not deleted.

**Differences from section 3** (also in the Phase 6 report)

- `docs/wireframes_final/` doesn't exist, so the screens were not compared with the design canvas; only with the section 3 text.
- Meeting view: the transcript is a list of turns with window chips and the selected window highlighted, not separate chunk cards (windows overlap by 5 turns, so cards would repeat turns). Clicking a window or a turn filters the triples to it, as specified.
- Graph: entity types are checkboxes with counts (the spec says a dropdown); "Show source transcript chunks" sits in the node panel, per entity.
- Ask: each meeting's lines are grouped rows inside one answer card rather than one card per meeting.
- The audio player and recent questions are Phase 5.

## Phase 5: extras (2026-12-06), done

- **Audio player** (`32e69dc`): on the Meeting view when the meeting has audio on this machine (`GET /meetings/{id}/audio`, range requests work, 206; 404 for an unknown meeting). Clicking a transcript turn plays from that turn. A reprocessed frozen meeting falls back to the frozen MP3 (same transcript, same timings).
- **Recent questions** (see the commit after `32e69dc`): the last 8 Ask questions in the side panel, kept in this browser's localStorage only (reads and writes wrapped in try/catch), click to reuse, "clear".
- **Search on the Meetings screen:** already there before this run (meeting, date and speaker search); skipped, as the phase says.

## Phase 6: report (2026-12-06), done

Final run on `ui-complete` at `4dd6166`, one suite at a time: every safe suite passed (the table is in `docs/ui_build_report.md`); frontend typecheck and build pass; `export_frozen_stats --check` 362 / 469, 8/8, per meeting 47 / 96 / 132 / 104 / 90; `report_graph.py` 8 passed, 362 / 469; label files unchanged. Memory pressure 1 to 2, never red.

Two late fixes, found while writing the risks, both tested:

- **Decision:** `GET /jobs/current` returns the active job, or one that ended in the last 30 minutes, else nothing. Otherwise today's failed `broken_demo` test job (left in the gitignored `results/track_a/jobs/`; no deletions in this run) would have shown in the tracker and table during the demo. `test_jobs` 92 passed (2 new checks), `test_api` 25 passed.
- **Decision:** Vite listens on `127.0.0.1` (`server.host`). It had bound only `[::1]`, so `DEMO.md`'s `http://127.0.0.1:5173` would not have connected. Checked: `127.0.0.1:5173` answers 200; typecheck and build pass.

Servers I started were stopped (the :8001 backend and Vite). Adithya's :8000 backend (pid 29766) was never touched and is still on the Dec 4 code; it needs a restart from `ui-complete` before the new UI is used (report, risk 1).

Report: `docs/ui_build_report.md`. Run 1 stops here.
