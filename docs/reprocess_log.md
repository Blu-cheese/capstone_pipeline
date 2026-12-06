# Run 2 log: demo copy, reprocessed 003 and 005, meeting_006

Run 2 of `docs/TRACK_A_UI_FINAL.md`, as pasted on 6 Dec 2026 (the pasted text has no step 5b, so no held-out QA runs on the demo copy and `heldout_questions.json` stays closed). Branch `ui-complete`, starting at `d55c4d9`. One entry per step; the summary is `docs/reprocess_report.md`.

## Before step 1: the run 2 additions

- `Bash(git push *)` removed from `capstone_project/.claude/settings.local.json` (gitignored). Nothing pushes until run 4.
- Old backend stopped: pid 29766, started Fri 4 Dec 11:53, `uvicorn app.backend.main:app --port 8000` (Dec 4 code). `kill` (SIGTERM), port 8000 free within 2 s.

## Step 1: demo container

Status: done.

- `docker stop -t 60 capstone-neo4j`: exit 0, clean. The main container stays stopped while the demo copy runs; the two never run together.
- Restored the run 1 dump (`~/capstone_dumps/neo4j_measured_20261206.dump`, sha256 `13c78523…4f99`, checked before the load) into a new named volume `capstone-neo4j-demo-data` with `neo4j-admin database load --from-stdin --overwrite-destination=true neo4j`, run with the main container's own image by ID (`sha256:f66304b9…6435`, `--pull never`). 44 files, the same count the dump wrote.
- New container `capstone-neo4j-demo`: same image ID; ports 7475 → 7474 and 7688 → 7687; volumes `capstone-neo4j-demo-data` (/data) and `capstone-neo4j-demo-logs` (/logs); same heap (512m) and page cache (256M) as the main one; password copied from the main container's environment through the shell environment, never on a command line; restart policy `no`, so it never comes up with Docker by itself; **stop timeout 60 s** (the main container's is 1 s, see DEMO.md), so a plain `docker stop capstone-neo4j-demo` shuts it down cleanly.
- Backend config: already in place from run 1 (`config.GRAPHS`). `TRACK_A_GRAPH=demo` in `.env` gives "demo copy" on `bolt://localhost:7688`; removing the line gives "measured" on 7687. `.env` has no `NEO4J_URI`, so nothing overrides the profile. Appended `TRACK_A_GRAPH=demo` to `.env` (no values printed).
- Demo copy before any change, with `TRACK_A_GRAPH=demo`: `export_frozen_stats --check` passes: 362 entities, 469 relations, `discussed` 147 (31.34%), 8/8, per meeting 47 / 96 / 132 / 104 / 90. Also 59 chunks, 589 `MENTIONED_IN`, 5 `:Meeting`, 409 `APPEARS_IN`, every relation has `chunk_ids`, vector index `chunk_embedding` ONLINE 100%.
- Backend: `ui-complete` at `d55c4d9` started on :8000 (pid 6641, `nohup`, log `results/track_a/logs/backend_8000.log`, folder added to `.gitignore`). `/health`: graph "demo copy", Neo4j 5.26.24 reachable, 362 entities, 59 chunks. `/models`: Flash-Lite (default) and 3.8 Flash available, Llama greyed out. `TRACK_A_NO_LLM` not set.

## Step 2: speaker mappings (STOP for Adithya's check)

Status: done, waiting for go.

- New script `app/backend/scripts/align_speakers_to_script.py`, no LLM. It parses `test_data/processed/meeting_00N.srt` with the pipeline's own parser (so the voice labels are exactly the ones the job's Confirm speakers step shows), aligns its words with the script's words (`difflib.SequenceMatcher`, autojunk off), gives each utterance the script turn holding most of its matched words, and gives each voice the character most of its utterances match.
- Outputs: `results/track_a/reprocess/meeting_003_speakers.json`, `meeting_005_speakers.json`. Each has the mapping, the frozen pipeline mapping, the changes, the checks, and for every voice every utterance with the script turn it matched (`script_text`) and the matched word count.

| meeting | voice | utterances | match the character | script character | frozen pipeline name |
|---|---|---|---|---|---|
| 003 | SPEAKER_0 | 55 | 55 | Jayashree | Jayashree |
| 003 | SPEAKER_1 | 39 | 39 | **Keshavan** | Kumar |
| 003 | SPEAKER_2 | 23 | 23 | Priya | Priya |
| 003 | SPEAKER_3 | 26 | 26 | **Kumar** | Keshavan |
| 005 | SPEAKER_0 | 19 | 18 (1 unmatched) | Priya | Priya |
| 005 | SPEAKER_1 | 43 | 43 | **Jayashree** | Keshavan |
| 005 | SPEAKER_2 | 50 | 49 (1 unmatched) | **Keshavan** | Jayashree |
| 005 | SPEAKER_3 | 22 | 22 | Kumar | Kumar |

- The only changes from the frozen maps are the two known swaps (Kumar/Keshavan in 003, Jayashree/Keshavan in 005). No voice has a single utterance matching another character. 93.9% (003) and 94.7% (005) of transcript words matched script words; the script turn order never goes backwards. Every check passes: every voice mapped, no character twice, all on the roster, every script character has a voice.
- Weak matches are numbers and spellings ("Item 3." vs "Item three", "Jai Sri" vs "Jayashree"), all inside the right turn.
- The 2 unmatched utterances in 005, checked by hand: "Bosh." (SPEAKER_2) is Keshavan's "Bosch." in the script, so it's right. **"60." (SPEAKER_0, 228.5 s) is Jayashree's "Sixty." in the script, but diarization put it in Priya's voice**; the rest of that sentence ("They've asked for a date in April.") is in Jayashree's voice. A per-voice mapping can't fix one utterance, so the reprocessed 005 will still show "Priya: 60." One word; noted, not fixed.

Adithya's go (both mappings approved as derived; the naming call per meeting is fine; leave the "60." line as diarized and note it in the report; the meeting_006 script is `test_scripts/script_06_lab_and_mou_followup.txt`; DEMO.md must say the demo container is started by hand and the main one is always stopped with `docker stop -t 60 capstone-neo4j`).

## Step 3: delete 003 and 005 from the demo copy

Status: done.

- **Fixed first:** run 1's `ingest._delete_meeting` (used by an upload with "replace") deleted *every* entity in the graph with no RELATION and no MENTIONED_IN, not only the deleted meeting's. Harmless today (the graph had 0 such entities), but a replace could have removed another meeting's isolated entities. New `ingest.delete_meetings(tx, ids)`: collects the entities the meetings touch (relations or mentions) first, and deletes only those left with neither. `_delete_meeting` now calls it.
- New script `app/backend/scripts/demo_delete_meetings.py`. It refuses (exit 2) unless: its config is "demo copy" on port 7688 and not the measured graph; the :8000 backend's `/health` says "demo copy"; `capstone-neo4j` is not running and `capstone-neo4j-demo` is. It runs the delete once and rolls it back (dry run), checks nothing moved, then runs it for real in one transaction and checks the counts match. Before and after it snapshots every meeting: the app's own per-meeting stats plus hashes of each meeting's relations (all properties), chunks, mentions and first-seen entities.
- Result (`results/track_a/reprocess/delete_003_005.json`): dry run and real run identical: 222 relations (132 + 90), 27 chunks, 276 MENTIONED_IN, 172 entities touched, 156 deleted (exactly the 156 that had relations only in 003 or 005). The 16 others keep their relations in 001, 002 or 004.
- **001, 002 and 004 unchanged**, every count and every hash:

| meeting | relations | discussed | share | chunks | MENTIONED_IN | first-seen entities | entities touched |
|---|---|---|---|---|---|---|---|
| 001 | 47 | 6 | 0.128 | 9 | 70 | 51 | 51 |
| 002 | 96 | 31 | 0.323 | 11 | 120 | 82 | 89 |
| 004 | 104 | 32 | 0.308 | 12 | 123 | 67 | 83 |

- Totals: entities 362 → 206, relations 469 → 247, discussed 147 → 69, chunks 59 → 32, MENTIONED_IN 589 → 313, isolated entities 0 → 0. The 5 hand-made `:Meeting` nodes stay; `APPEARS_IN` 409 → 244 (the deleted entities' edges went with them; nothing in the app reads these).
- Backend restarted on the new code (pid 11086): `/meetings` lists 001, 002, 004 on "demo copy".
- **Tests and the graph switch.** With `TRACK_A_GRAPH=demo` in `.env`, `test_jobs` and `test_guards` fail (20 and 11) because they assume the default graph is "measured" and read the live measured graph. Pinned to measured in the shell, `test_jobs` passes 90 of 91 (the one failure needs Neo4j on 7687, stopped now) and `test_guards` fails only its live-graph and "default is measured" checks. No regression from the delete change; the full suites run again in step 8 on the measured setup. Nothing real was touched: the tests use temp folders and fakes, and the demo copy still read 206 / 247 afterwards.
