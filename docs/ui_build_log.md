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
