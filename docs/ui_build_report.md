# Track A UI build: run 1 report

Run 1 of `docs/TRACK_A_UI_FINAL.md`, 6 Dec 2026, on branch `ui-complete` (cut from tag `demo-safe-dec6` = `63b1588`). Nothing was merged or pushed. The full decision log is `docs/ui_build_log.md`; this is the summary to check before run 2.

## Checklist item 5: can we move on to run 2?

| Check (TRACK_A_UI_FINAL.md §10, step 5) | Result |
|---|---|
| Every safe suite passes | **Yes.** 14 suites, 0 failures (table below). One test function skipped, as on Dec 4 |
| Frozen checks show 362 and 469 | **Yes.** `export_frozen_stats --check`: 362 / 469, `discussed` 147, 8/8, per meeting 47 / 96 / 132 / 104 / 90; `report_graph.py`: 8 passed, 362 / 469 |
| A screenshot of every screen | **Yes.** 13 in `docs/screenshots/final/`: 6 screens (Meetings three ways) and 6 states |
| The broken transcript fails at parse in the UI | **Yes.** Uploaded through the UI to the :8001 backend: failed at Parse, later stages not run, nothing written, no LLM call |
| The confirm-speakers pause and resume test passes | **Yes.** `test_jobs.test_full_transcript_job` (pause, cards, confirm, finish) plus rejected mappings and cancel |
| No LLM calls were made | **Yes.** All tests use fakes; the :8001 backend ran with `TRACK_A_NO_LLM=1`, which makes every backend LLM call refuse; its log has no LLM activity |

## Phases

| Phase | Status | Commits |
|---|---|---|
| 0. Permissions | done | (settings file, gitignored, docs repo) |
| 1. Safety net: tag, dump, branch | done | `82212f7` |
| 2. Guard the frozen numbers | done | `96d9a4d` |
| 3. Backend | done | `668dc6c` |
| 4. Frontend | done | `9d03204` |
| 5. Extras | done (search was already there) | `32e69dc` audio player, `4dd6166` recent questions |
| 6. Report | done | this commit |

**Phase 1.** Tag `demo-safe-dec6` = `63b1588` (`track-a-ui` fast-forwarded to `demo-fixes`). Dump `/Users/adithyashetty/capstone_dumps/neo4j_measured_20261206.dump` (sha256 `13c78523…4f99`), taken offline with the container's own image (by image ID, `--pull never`); counts identical before and after.

**Phase 2.** The frozen stats (13 queries and `report_graph.py`) count only the 5 frozen meetings, so a sixth meeting can't move them. New and reprocessed meetings write to `results/track_a/meetings/<graph>/<id>/`, never `output/`. `pipeline.py` fails loudly without Neo4j, never writes `output/`, and on the measured graph refuses `--clear-graph` and the frozen meeting ids. An unknown voice is an error, not Priya's voice. Speaker warnings (named by elimination, named after someone the voice addresses) flag exactly the two mislabelled chairs on the real 003 and 005 transcripts and nothing in 001, 002, 004. `config.GRAPH_NAME` ("measured" / "demo copy"); replacing a frozen meeting is refused on the measured graph. **The Neo4j password no longer goes on any command line** (it did, in the frozen check, before this run).

**Phase 3.** Upload and jobs: `POST /meetings` (audio or diarized transcript), one job at a time, stages diarize / parse / confirm_speakers / extract / resolve / write, the pause for a person to confirm speakers, cancel. `run_meeting` is shared with the CLI (CLI output byte-identical to the tag's). The write is one transaction with the CLI's own per-triple statement, the chunks, MiniLM vectors and `MENTIONED_IN`. Models: Flash-Lite (default), Gemini 3.8 Flash (thinking `low`, as Track B's labeller), Llama 3.1 8B greyed out (downloaded, but the Ollama server isn't running). `/ask` modes auto / graph / transcript. `/health` names the graph. Ask feedback to its own file. Hybrid retrieval was already fully wired; no gap.

**Phase 4.** All six screens and the states, per section 3 (see the log for each). Screenshots were taken with no LLM call: the Ask answer is the saved real response `gpu_answer_now.json`, and the paused and running jobs are JSON the real job runner produced with fakes.

**Phase 5.** Audio player on the Meeting view (click a turn to play from it); recent questions on Ask (this browser only).

**Phase 6, two late fixes.** `GET /jobs/current` now returns an active job, or one that ended in the last 30 minutes, and otherwise nothing; before, today's failed `broken_demo` test job would have sat in the tracker during the demo. Vite now listens on `127.0.0.1` (it had bound only `[::1]`, so `DEMO.md`'s `http://127.0.0.1:5173` would not have connected).

## Tests (final run, one suite at a time, `ui-complete`)

| Suite | Result |
|---|---|
| backend `test_parser_checks` | 39 passed |
| backend `test_frozen_stats` | 16 passed |
| backend `test_guards` (new) | 61 passed |
| backend `test_jobs` (new) | 92 passed (after the `/jobs/current` fix; 90 in the full run before it) |
| backend `test_labels` | 29 passed |
| backend `test_api` | 25 passed |
| backend `test_ask`, 11 of 12 functions | 46 passed. **Skipped** `test_live_generated_write_is_rejected`: it sends a real `CREATE` to Neo4j (skipped on Dec 4 too). Run 3 adds a pre-check that stops write clauses before they reach Neo4j |
| `tests/test_track_a_guards` (new) | 53 passed |
| `tests/test_parsers`, `test_pipeline_fixes`, `test_labeller`, `test_harness`, `test_conditions`, `test_final_packet`, `test_fkd` | 39, 87, 59, 16, 116, 120, 59 passed |
| frontend typecheck, build | pass, pass (build to a scratch folder; the chunk-size warning is pre-existing) |

Label files unchanged (both sha256 `d5615186…938e`). Memory pressure stayed at level 1 to 2 (green to yellow), never red, so no step had to wait.

## What still differs from section 3

1. **No design comparison.** `docs/wireframes_final/` doesn't exist, so the screens were checked against the section 3 text only. Save the six artboards there if you want a side-by-side.
2. **Meeting view transcript** is a list of turns with window chips and the selected window highlighted, not separate chunk cards: windows overlap by 5 turns, so cards would print those turns twice. Clicking a window or a turn filters the triples to it, as specified.
3. **Graph:** entity types are checkboxes with counts, not a dropdown. "Show source transcript chunks" is in the node panel (per entity), not the filter column.
4. **Ask:** each meeting's answer lines are grouped rows inside one answer card, not one card per meeting.
5. **Labels** can't be given on uploaded or reprocessed meetings: the buttons are greyed out with a note, so a demo click can never attach to the wrong triple.

## Risks for a live demo

1. **Restart the backend on `ui-complete` before using this UI.** Adithya's :8000 backend (pid 29766) still runs the Dec 4 code from memory. The new UI against it would get 404s for `/models`, `/jobs/current` and `/ask/feedback`: the model list would be empty and uploads impossible. Restart it from `ui-complete` (same command as DEMO.md).
2. **The upload path has never run for real.** Run 1 used fakes for naming, extraction, embeddings and the graph write, by rule. The first real run is run 2 (reprocessing 003 and 005 on the demo copy); that's where a problem in the real write transaction or a Gemini call would show. Run 2 should go before anyone rehearses the upload.
3. **Ask and upload need Gemini and the network.** A failed naming call is not fatal (the Confirm screen says "choose them by hand"); a failed extraction fails the job with nothing written. Keep the phone hotspot ready.
4. **One job at a time, including while it waits.** A job paused at Confirm speakers blocks every other upload (409) until it's confirmed or cancelled. Cancel it from the tracker. A job can't be cancelled while it writes (a few seconds).
5. **Backend restarts lose jobs in flight.** A job that was running or waiting is reloaded as failed ("the backend restarted during this job"); nothing was written. Upload again.
6. **The live graph is chosen by `.env`.** `TRACK_A_GRAPH=demo` gives "demo copy" on bolt 7688 (the container run 2 creates); unset is "measured". The header badge always says which, and replacing a frozen meeting is refused unless the name says "demo copy" and the port isn't 7687.
7. **Speaker naming uses Flash-Lite** even when 3.8 Flash is chosen for extraction (the frozen naming model).
8. **Known limitations unchanged on the measured graph:** the cafeteria trap, and the speaker swaps in 003 and 005 (run 2 fixes them on the demo copy only).
9. **`TRACK_A_NO_LLM`** must not be set on the demo backend, or Ask and uploads refuse. It is not in `.env`; it was only set on the :8001 screenshot backend.
10. **Memory.** Neo4j, backend, Vite and Chrome fit at yellow pressure today. Don't run diarization during the demo (decision 6).
11. **Left on disk (gitignored):** `results/track_a/jobs/<id>/` for the `broken_demo` test upload. Harmless now that `/jobs/current` hides jobs that ended over 30 minutes ago.

## Not done in run 1, by design

No meeting was ingested, nothing was written to Neo4j, no label was posted, no Gemini call was made, no diarization ran, and `heldout_questions.json` was not opened. The `.env` demo-labels line is unchanged.
