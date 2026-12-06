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

## Step 4a: reprocess meeting_003 (first real extraction and graph write)

Status: done, checked end to end.

- New script `app/backend/scripts/reprocess_meeting.py`: drives the running :8000 backend through the real HTTP upload path, as the UI does (refuses unless `/health` says "demo copy"). POST /meetings with `test_data/processed/meeting_003.srt` (kind transcript), attendees from the script (Jayashree, Keshavan, Kumar, Priya), model `gemini-2.5-flash-lite` (frozen), date 2026-01-27 (`data/meeting_dates.json`), replace false (003 was already deleted). It waits at Confirm speakers, saves the naming proposal, confirms the step 2 mapping, waits for the write. Cancels the job if anything fails while it waits (didn't happen). Record: `results/track_a/reprocess/meeting_003_job.json`.
- **The naming model repeated the frozen mistake:** SPEAKER_1 → Kumar (by elimination), SPEAKER_3 → Keshavan. Both run 1 warnings fired on SPEAKER_1 ("no usable name… only attendee left", "addresses 'Kumar' in its own lines"). The confirmed mapping replaced it: SPEAKER_1 Keshavan, SPEAKER_3 Kumar.
- Stage timings (job `4794f2cbe22a`): diarize skipped; parse 0.0 s (143 turns, 4 voices); confirm_speakers 2.0 s (naming call plus the script's confirm); extract 40.8 s (14 of 14 windows, no failures); resolve 0.0 s (133 triples); write 7.7 s (MiniLM embeddings plus one transaction). 50.8 s submit to done. Memory 30% free before, 47% after.
- Write: 133 relations, 14 chunks, 133 relations linked to chunks (`cited_links`). The frozen 003 had 132 relations; Flash-Lite at temperature 0 isn't deterministic, and the speaker names in the windows changed.
- Checks (`app/backend/scripts/demo_reprocess_check.py`, read-only, `results/track_a/reprocess/check_003.json`), all pass: graph counts equal the job's write counts; every relation has chunk ids that exist; both ends of every relation have MENTIONED_IN to its chunk; all 208 chunk lines (14 windows, overlap included) carry the confirmed name for their utterance; no voice label left; folder `results/track_a/meetings/demo/meeting_003/` (meeting.json, triples.json, transcript.srt, speaker_map.json, aliases.json, coverage.json); `output/`, `test_data/processed/`, rosters, dates and frozen speaker maps unchanged in git. 001, 002, 004: relations, chunks and mentions identical to right after the delete.
- API: `/meetings` lists 003 as "Reprocessed", source folder, 133 relations; `/meetings/meeting_003` opens with "Keshavan: All right, let's begin."; labels greyed out (labellable false); audio is the original 003 MP3.
- 003 stats: 133 relations, `discussed` 58 (43.6%; frozen 003 was 44.7%, 59 of 132), 14 chunks, 162 MENTIONED_IN, 103 new entities. Demo copy now: 303 entities, 380 relations, discussed 33.4%.
- **Entity dates drift (found, not fixed yet).** The write statement sets `last_seen` / `last_meeting` on every write, regardless of date, and the step 3 delete leaves survivors' `last_*` pointing at the deleted meetings. After 003: 15 entities' `last_meeting` isn't the latest meeting their relations come from: 10 say 003 but also appear in the later 004 (write order), 2 say 003 but the new 003 doesn't mention them (left from the delete), 3 still say the deleted 005. `first_meeting` is consistent everywhere (0 off). This is why 001's first-seen entities' property hash moved while its relations, chunks and mentions didn't. Ask's Cypher schema and the entity panel both expose `last_seen`. Measured again after 005, then decided in step 5.

## Step 4b: reprocess meeting_005

Status: done.

- Same script and settings: `test_data/processed/meeting_005.srt`, attendees Jayashree, Keshavan, Kumar, Priya, Flash-Lite, 2026-02-28. Record `results/track_a/reprocess/meeting_005_job.json`, job `bb558c7f2c4e`.
- **The naming model repeated the frozen swap again:** SPEAKER_1 → Keshavan (by elimination, warned), SPEAKER_2 → Jayashree (warned: "addresses 'Jai Sri' in its own lines"). One warning on each wrong voice. Confirmed: SPEAKER_1 Jayashree, SPEAKER_2 Keshavan.
- Stage timings: parse 0.0 s (134 turns, 4 voices); confirm_speakers 2.0 s; extract 33.3 s (13 of 13 windows); resolve 0.0 s (96 triples); write 1.2 s. 38.2 s submit to done. Memory 45% free before, 49% after.
- Write: 96 relations (frozen 005: 90), 13 chunks, 96 relations linked to chunks.

## Step 5: checks, entity dates, the GPU question

Status: done.

- `demo_reprocess_check meeting_003 meeting_005` (`results/track_a/reprocess/check_003_005.json`): every check passes for both meetings. 003: 208 chunk lines, 005: 194 chunk lines, every one carrying the confirmed name for its utterance; no voice label left; counts equal the job writes; every relation has valid chunk ids and MENTIONED_IN on both ends; folders in `results/track_a/meetings/demo/`; frozen files unchanged in git. 001, 002, 004: relations, chunks and mentions identical to right after the delete.
- The "60." line in 005 (228.5 s) stays as diarized: it reads "Priya: 60." in chunk text, and the check counts it as correct because it follows the confirmed per-voice mapping. A diarization slip the mapping can't fix.

| meeting | relations | discussed | share | chunks | MENTIONED_IN | new entities | entities touched |
|---|---|---|---|---|---|---|---|
| 001 | 47 | 6 | 12.8% | 9 | 70 | 51 | 51 |
| 002 | 96 | 31 | 32.3% | 11 | 120 | 82 | 89 |
| 003 (new) | 133 | 58 | 43.6% | 14 | 162 | 103 | 108 |
| 004 | 104 | 32 | 30.8% | 12 | 123 | 67 | 83 |
| 005 (new) | 96 | 34 | 35.4% | 13 | 127 | 68 | 84 |

- Frozen 003 / 005 for comparison: 132 relations, 59 discussed (44.7%) / 90 relations, 51 discussed (56.7%).
- **Demo copy totals: 371 entities, 476 relations, `discussed` 161 (33.8%)**, 59 chunks, 602 MENTIONED_IN, 0 isolated entities. Measured graph: 362 / 469 / 31.3%. The 5 `:Meeting` nodes stay, `APPEARS_IN` 244 (the reprocessed meetings' entities have none; nothing reads them).
- **Entity dates repaired on the demo copy.** After 005, 9 entities still had a `last_meeting` that isn't the latest meeting their relations come from: 6 said 003 but also appear in the later 004 (write order), 2 said 003 and 1 said 005 for meetings that no longer mention them (left from the delete). Among them "Applied Deep Learning" (the Graph demo entity: its panel would have said last seen 27 Jan, meeting_003) and "Meera" (last seen 005, which no longer mentions her). New script `app/backend/scripts/demo_fix_entity_dates.py` (demo guard, dry run, one transaction, each update conditional on the old values): sets first_* / last_* to the earliest / latest meeting of the entity's relations, which is what writing the meetings in date order gives. 9 changed, all `last_*` only; 0 off after. Old and new values: `results/track_a/reprocess/entity_dates_fix.json`. The write statement itself is unchanged (not before the freeze): the live upload of 006 is in date order, so it isn't affected. An upload of an older meeting after newer ones would drift again; noted in the report.
- **GPU question, once** (`results/track_a/reprocess/gpu_answer_demo.json`, POST /ask on :8000, code `db220b9`, graph "demo copy", 6.0 s, mode cypher+chunks, 11 lines, 0 dropped uncited). **All 10 amounts in `docs/gpu_check.md` are there, in the same meetings** (001: 75,000, 3 lakhs; 002: 1.12, 4.5, 2.2, 2.2 lakhs; 004: 1.12 lakhs, 95,000, 1.9, 1.9 lakhs); 005 no match. **Two lines more than the measured answer**, both true and correctly cited:
  - 003: "2.2 lakhs was approved for Phase 1.", citing Jayashree 03:01 (`meeting_003#u049`), quote exactly the transcript; script `script_03:74`, JAYASHREE: "Two point two lakhs approved for phase one." So the premise that 003 holds no GPU prices isn't quite right: it restates the phase 1 figure (gpu_check.md already noted this). The measured graph's 003 was no match.
  - 004: "We had planned 2.2 lakhs for phase 2.", citing Pavan 01:20 (`meeting_004#u025`, transcript "2.2 locks again"); script `script_04:43`. This is the nice-to-have that failed all 4 runs of the old check.
  - The GPU check's own scorer (`gpu_check.score`): pass; both nice-to-haves true; no "004 2.2 lakhs approved" claim. The measured answer's extra 002 line "GPU prices have gone up significantly" (no amount) is not in this one.
- Not run: step 5b (held-out QA on the demo copy). It's in the committed plan but not in the pasted run 2, so `heldout_questions.json` stayed closed.

## Step 6: demo-ready dump and the reset script

Status: done.

- Counts saved first: `results/track_a/reprocess/demo_ready_counts.json` (totals, per meeting, vector index, and the dump's path, size and sha256).
- Dump, offline: `docker stop -t 60 capstone-neo4j-demo` (exit 0), `neo4j-admin database dump neo4j` with `--volumes-from capstone-neo4j-demo` and the container's own image by ID (`--pull never`), 51 files; container started again, reachable in about 6 s. **`~/capstone_dumps/neo4j_demo_ready_20261206.dump`**, 1,321,900 bytes, sha256 `f3421f284b3fb3c13d55d1302bdfb2c3b2a0d231ee1258c8b57e3d0c939d5c92`. Outside the repo, next to the run 1 dump (unchanged).
- **`scripts/reset_demo_graph.sh`**: refuses if `capstone-neo4j` (measured) is running, if the demo container doesn't exist, or if the dump's sha256 isn't demo-ready's. Takes the image and the /data volume from the demo container itself, stops it with `-t 60`, loads the dump from stdin with `--overwrite-destination=true`, starts it, then `app/backend/scripts/demo_graph_counts.py` (read-only, refuses unless on the demo copy) waits for Neo4j and the vector index and checks every total and per-meeting count against demo-ready. Finally it calls the :8000 backend's `/health` twice: right after a Neo4j restart the backend's pooled connections are stale and the first `/health` says "unreachable" once (seen on the first trial; the next call was fine).
- Tried it twice: 23.6 s each; every count PASS (371 entities, 476 relations, discussed 161, 59 chunks, 602 MENTIONED_IN, 0 isolated, each meeting's relations, chunks, mentions and discussed), vector index ONLINE, backend reachable. Also checked the refusal: pointed at the measured dump, it refused on the sha256 before touching anything (exit 2).

## Step 7: meeting_006

Status: done. Not ingested anywhere.

- **Script.** Committed Adithya's file as added first (`af5e2bf`, sha256 `25aadc71…ecff`, title-case names), then converted it in place to the other scripts' format: header (title, duration, the 4 speakers with roles as in Scripts 1, 2, 4, setup note saying it's Claude-written and synthetic), `---`, upper-case speaker labels, a blank line between turns, wrapped at 72 columns. Checked with `generate_audio.parse_script`: 21 lines, the spoken text identical to the original line by line (226 words, digits kept as written; script 01 uses digits too). As added, the generator's parser would have read 0 lines (it only matches upper-case names).
- **Voices:** all four exist in `VOICE_MAP` and are distinct: JAYASHREE en-IN-NeerjaNeural, MEERA en-AU-NatashaNeural, PAVAN en-US-GuyNeural, RAMESH en-IN-PrabhatNeural (`check_voices` passed).
- **Edge-TTS was broken, fixed without touching any environment.** First attempt (conda base, `edge-tts` 7.2.8, the env the other audio came from): all 21 lines failed after 5 attempts each (410 s), nothing written. One probe call showed why: HTTP 403 at the websocket handshake; Microsoft rejects that version's `Sec-MS-GEC-Version`. Installed `edge-tts` 7.3.1 (13 Oct 2026, not the 6-day-old 7.4.2) into a throwaway venv in the session scratchpad with conda base's site packages (pydub, audioop-lts); conda base still has 7.2.8. Probe OK, then the unchanged `generate_audio.py`: 21 of 21 segments, no retries, 41 s, **137.8 s of audio**, 0.610 s/word (the generator's floor is about 0.54; nothing dropped), 551,660 bytes, sha256 `93881d6a…2bb`. **Future audio generation needs edge-tts ≥ 7.3 in conda base.**
- **Before diarizing:** Vite wasn't running. Stopped the :8000 backend and `capstone-neo4j-demo` (`-t 60`, exit 0; step 8 restarts on measured anyway): no containers running. Still open and not mine to close: Opera, VS Code (this session), Docker Desktop's VM (616 MB). Memory 33% free, pressure level 2 (yellow), not red, so no wait.
- **Diarization, once:** the upload path's exact command (`config.DIARIZE_*`: conda `whisper-diarization` env, `--device cpu --no-stem --whisper-model medium.en --batch-size 8`), in a scratch folder. Exit 0. **255 s wall** (752 s user CPU). **Peak memory: max resident 2.91 GB, peak footprint 4.96 GB** (`/usr/bin/time -l`). System memory sampled every 5 s (51 samples, `results/track_a/reprocess/meeting_006_diarize_memory.txt`): lowest 29% free, pressure level 1 in 45 samples and 2 in 6, never red.
- **Result:** 4 voices, 43 cues; the 21 turns match the script's 21 one for one. ASR slips: "1.9 **locks**" (lakhs, as in 004), "the **enforcer's** agreement" (Infosys), "Pawan", "Jaishri", Meera's "ma'am" dropped, "Dr. Tetna" split at the period.
- **Saved:** `demo/meeting_006_transcript.txt` (as asked; sha256 `14bd435e…16bf`) and **`demo/meeting_006_transcript.srt`** next to it (`22777f4d…f6c7f`). Both pass the upload job's parser (`prefer_srt=False`): the .srt gives 43 turns with real timings (to 137.8 s); the .txt gives 21 turns with *made-up* timings (to 84.0 s), so citations would show wrong times. **Upload the .srt in the demo.** The audio and the raw diarizer outputs are also in `whisper-diarization/` next to the other five (gitignored there, local only).
- **Expected Confirm speakers mapping** (aligner, no LLM; both files agree, every utterance matches its character): **SPEAKER_0 Ramesh, SPEAKER_1 Jayashree, SPEAKER_2 Meera, SPEAKER_3 Pavan**. `results/track_a/reprocess/meeting_006_speakers_srt.json` / `_txt.json`. The aligner gained `--transcript` / `--out` and meeting_006 (no roster entry: its script's cast stands in); the approved 003 and 005 outputs are identical with the change (checked, apart from the timestamp).

## Step 8: back to the main container

Status: done.

- `capstone-neo4j-demo` was already stopped (step 7); removed the `TRACK_A_GRAPH=demo` line from `.env` (no values printed; keys left: OPENAI_API_KEY, LLM_MODEL, GROQ_API_KEY, TRACK_A_LABELS_FILE); `docker start capstone-neo4j` (started in about 8 s); backend restarted on :8000.
- **Badge:** `/health` says "measured", 362 entities, 59 chunks. Screenshot `docs/screenshots/final/07_badge_measured_after_run2.png` (Vite started for it, then stopped): header "Graph: measured · Neo4j: connected", Meetings 5 / 362 / 469 / 31.3%, every meeting "In graph" with the frozen counts.
- **Frozen checks:** `export_frozen_stats --check` holds (362 / 469, discussed 147 = 31.34%, 8/8, per meeting 47 / 96 / 132 / 104 / 90); `report_graph.py` 8 passed, 0 failed.
- **`triple_labels.jsonl` unchanged:** sha256 `d5615186db9ca981f54baa42573ae07c9e7dedc8e9e72425b1da20e85274938e`, last commit `0684bbf`; nothing under `results/track_a/` modified in git.
- **Entity dates on the measured graph:** first_meeting / last_meeting agree with the relations for all 362 entities (0 off), so step 5's repair rule is the measured graph's own meaning.
- **Every suite on the measured setup:** backend `test_parser_checks` 39, `test_frozen_stats` 16, `test_guards` 61, `test_jobs` 94 (92 + 2 new), `test_labels` 29, `test_api` 25, `test_ask` 46 (11 of 12 functions; the live write probe skipped, as before); pipeline `test_parsers` 39, `test_pipeline_fixes` 87, `test_labeller` 59, `test_track_a_guards` 54 (53 + its voice check now also covers script 06), `test_harness` 16, `test_conditions` 116, `test_final_packet` 120, `test_fkd` 59. 0 failures.
- **Fix found by the screenshot:** the tracker showed the meeting_005 reprocess job (run on the demo copy) while the app was on the measured graph: `/jobs/current` showed any job that ended in the last 30 minutes, whichever graph it ran on. `Runner.recent()` now takes the graph, and `/jobs/current` and `/meetings` only show jobs run on the live graph (the job record already stored it). 2 new checks in `test_jobs`. After a restart: `/jobs/current` null on measured; `/meetings` lists only the two run 1 `broken_demo` jobs (measured).

## Step 9: DEMO.md and the report

Status: done.

- `docs/DEMO.md` rewritten for the demo copy: the two graphs and the rules (one at a time; the demo container started by hand, no restart policy; the main one always stopped with `docker stop -t 60 capstone-neo4j`), switching both ways, the demo-day start order with the reset, the reset script, the live upload of meeting_006 (the .srt, a date after 28 Feb, the attendees, the expected speaker mapping with a line per voice), the broken file, labelling on meeting_002, the demo copy's Ask expectations, known limits, troubleshooting, shut down. Checked against the code: the "demo copy" badge (no separate banner: the Meeting view's "Demo mode" banner is the labels file), 006's 4 extraction windows.
- `docs/reprocess_report.md`: the summary for checklist item 7.

## Step 5b (run separately on 7 Dec, missing from the pasted run 2)

Status: done. No code, Ask behaviour or data changed.

- Run 0's baseline is committed (`a1b65e4`, clean in git).
- Switched to the demo copy as DEMO.md section 1 says: `docker stop -t 60 capstone-neo4j`; `docker start capstone-neo4j-demo`; `scripts/reset_demo_graph.sh` PASS (demo-ready); `TRACK_A_GRAPH=demo` added to `.env`; backend restarted with DEMO.md's command. `/health`: "demo copy", 371 entities. Vite wasn't needed for the API and wasn't started.
- Ran every question in `heldout_questions.json` through POST /ask with **run 0's runner script, byte for byte** (`cmp` against the scratchpad original): 3 passes in sequence, one request at a time, mode auto, scope 'all' sent with no filter (Ask's scope: meeting_001 to 005, the same five ids as run 0; 57 requests) and H20 with `meetings=['meeting_003']` (3 requests). Code `ui-complete` at `39cbe3e`, clean tree. Ask since run 0: only the LLM guard (no-op here) and the default scope coming from the live graph (same ids); `query.py` and `retrieval.py` unchanged.
- **`results/track_a/qa_heldout_demo_copy.json`**: 60 of 60 HTTP 200, 0 errors, 0 extraction errors; 00:37:52 to 00:40:51 IST. Meta: protocol, code, graph (with the reset and the demo-ready dump), config, questions file sha256 before and after (unchanged), label files before and after (unchanged). Not scored, summarised or judged; no question printed.
- The demo copy still matches demo-ready afterwards (Ask is read-only).
