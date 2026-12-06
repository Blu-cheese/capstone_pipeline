# Track A run 2 report: demo copy, reprocessed 003 and 005, meeting_006

Run 2 of `docs/TRACK_A_UI_FINAL.md`, 6 to 7 Dec 2026, on branch `ui-complete` (from `d55c4d9`). Nothing was merged or pushed. The step-by-step log is `docs/reprocess_log.md`; this is the summary to check before run 3. The pasted run 2 had no step 5b, so no held-out QA ran on the demo copy and `heldout_questions.json` stayed closed.

## Checklist item 7: can we move on to run 3?

| Check (TRACK_A_UI_FINAL.md §10, step 7) | Result |
|---|---|
| 001, 002 and 004 unchanged | **Yes.** On the demo copy, their relations, chunks and mentions match the measured graph count for count and hash for hash, after the delete and after both reprocesses: 47 / 96 / 104 relations, 9 / 11 / 12 chunks, 70 / 120 / 123 mentions, `discussed` 6 / 31 / 32 |
| The GPU amounts match `gpu_check.md` | **Yes, plus two.** All 10 amounts, in the same meetings; 005 no match. Two more true, cited lines: 003 "2.2 lakhs approved for Phase 1" (Jayashree restating it, `script_03:74`) and 004 "planned 2.2 lakhs for phase 2" (the nice-to-have that failed all 4 old runs). The GPU check's scorer: pass, both nice-to-haves |
| `demo-ready` dump and `scripts/reset_demo_graph.sh` exist | **Yes.** `~/capstone_dumps/neo4j_demo_ready_20261206.dump` (sha256 `f3421f28…5c92`); the script restored it twice, every count PASS, about 24 s |
| `demo/meeting_006_transcript.txt` is saved | **Yes**, and `demo/meeting_006_transcript.srt` next to it. **Upload the .srt**: the .txt has no timings, so the parser makes them up (21 turns ending at 84 s instead of 43 turns ending at 137.8 s) |
| The main graph still shows 362 and 469 | **Yes.** `export_frozen_stats --check` holds (362 / 469, 31.34%, 8/8, 47 / 96 / 132 / 104 / 90); `report_graph.py` 8/8; badge "Graph: measured"; `triple_labels.jsonl` unchanged (`d5615186…938e`) |

## Steps

| Step | Status | Commits |
|---|---|---|
| Additions: `git push` permission removed, old backend (pid 29766) stopped | done | (settings file, gitignored) |
| 1. Demo container | done | `db220b9` |
| 2. Speaker mappings (STOP, approved as derived) | done | `db220b9` |
| 3. Delete 003 and 005 from the demo copy | done | `db220b9` |
| 4. Reprocess 003, then 005, through the upload path | done | `1958004`, `2681c3b` (meeting folders) |
| 5. Checks, GPU question | done | `1958004` |
| 6. demo-ready dump, reset script | done | `970e9dc` |
| 7. meeting_006 | done | `af5e2bf` (script as added), `cf0182e` |
| 8. Back to the main container | done | `5e7dac7` |
| 9. DEMO.md, this report | done | this commit |

## What came out

**The demo copy** is `capstone-neo4j-demo` (bolt 7688, browser 7475, its own volumes, the main container's image by ID). It has no restart policy and a 60 s stop timeout. `TRACK_A_GRAPH=demo` in `.env` switches the backend to it. At demo-ready it holds **371 entities, 476 relations, `discussed` 161 (33.8%)**, 59 chunks, 602 MENTIONED_IN.

**Speaker mappings** (text alignment, no LLM), approved as derived:
- 003: SPEAKER_0 Jayashree, SPEAKER_1 **Keshavan**, SPEAKER_2 Priya, SPEAKER_3 **Kumar**.
- 005: SPEAKER_0 Priya, SPEAKER_1 **Jayashree**, SPEAKER_2 **Keshavan**, SPEAKER_3 Kumar.
- Every utterance matches its voice's character, except two one-word lines in 005.

**Reprocessing**, through the real upload path on :8000 (Flash-Lite, frozen settings):

| | 003 | 005 |
|---|---|---|
| Job | `4794f2cbe22a` | `bb558c7f2c4e` |
| Parse | 0.0 s, 143 turns | 0.0 s, 134 turns |
| Confirm speakers (naming call) | 2.0 s | 2.0 s |
| Extract | 40.8 s, 14 of 14 windows | 33.3 s, 13 of 13 windows |
| Write (embeddings + one transaction) | 7.7 s | 1.2 s |
| Relations / chunks written | 133 / 14 (frozen: 132) | 96 / 13 (frozen: 90) |
| `discussed` | 58 (43.6%; frozen 44.7%) | 34 (35.4%; frozen 56.7%) |

- **The naming model proposed the frozen swaps again in both meetings.** The run 1 warnings flagged the wrong voice each time ("named by elimination", "addresses X in its own lines"). The confirmed mapping replaced the proposal.
- Every chunk line in both meetings (208 and 194, overlaps included) carries the confirmed name for its utterance.
- Both ends of every relation have MENTIONED_IN to its chunk.
- Outputs went to `results/track_a/meetings/demo/<id>/`; `output/` and the frozen files are unchanged in git.

**meeting_006:**
- **Script.** Your script was committed as you added it, then converted in place to the house format. The text is identical line by line. As added, the generator would have read 0 lines, because it only matches upper-case names.
- **Audio.** 137.8 s, 21 of 21 lines, 0.61 s per word, so nothing was dropped.
- **Diarization, once.** 255 s; peak memory 2.91 GB resident and 4.96 GB footprint; system memory never below 29% free and never red. It found 4 voices, and the 21 turns map one to one onto the script.
- **Expected mapping at Confirm speakers:** SPEAKER_0 Ramesh, SPEAKER_1 Jayashree, SPEAKER_2 Meera, SPEAKER_3 Pavan. DEMO.md lists a line for each voice.

## The diarization slip the mapping can't fix

In 005 at 228.5 s (03:48), the one-word utterance "60." belongs to Jayashree ("Sixty. They've asked for a date in April."), but diarization put it in Priya's voice (SPEAKER_0). The rest of the sentence is in Jayashree's voice. A speaker mapping names whole voices, so the reprocessed 005 still reads "Priya: 60." on that one line. As you decided, the transcript was left as diarized and not edited.

## Things I changed that the run didn't ask for

1. **The upload's "replace" path deleted every isolated entity in the graph**, not only the replaced meeting's (run 1's `ingest._delete_meeting`). It was harmless so far, because the graph had none, but a replace could have removed another meeting's isolated entities. The new `ingest.delete_meetings()` only deletes entities the meeting touched. Step 3 used it.
2. **Entity dates on the demo copy were repaired.** The write statement sets `last_seen` / `last_meeting` on every write, whatever the date. Reprocessing 003 after 004 existed, plus the delete, left 9 entities pointing at the wrong last meeting. Two of them show in the demo:
   - "Applied Deep Learning" would have said last seen 27 Jan (003), not 16 Feb (004);
   - "Meera" would have said last seen in 005, which no longer mentions her.

   A guarded script reset them to the latest meeting of their relations. That's exactly the measured graph's own rule: 0 of 362 entities are off there. The old values are in `results/track_a/reprocess/entity_dates_fix.json`. **The write statement is unchanged**, because the 006 upload is in date order. An upload of an older meeting after newer ones would drift again.
3. **Edge-TTS needed a newer client.** conda base's `edge-tts` 7.2.8 gets a 403 from Microsoft now, and every line failed. I used 7.3.1 in a throwaway venv in the session scratchpad; your conda env is untouched. Future audio generation needs `edge-tts` ≥ 7.3.
4. **The tracker showed a job from the other graph.** After switching back to measured, the meeting_005 reprocess job (run on the demo copy) appeared in the tracker. `/jobs/current` and `/meetings` now only show jobs run on the live graph, with 2 new checks in `test_jobs`.
5. **Four guarded helper scripts, each refusing unless on the demo copy:**
   - `demo_delete_meetings` (dry run, then one transaction);
   - `reprocess_meeting`, which drives the HTTP upload and confirm steps;
   - `demo_reprocess_check`;
   - `demo_fix_entity_dates`.

   Also `demo_graph_counts` for the reset script, and the aligner with `--transcript` for 006.
6. **The reset script warms the backend.** Right after a Neo4j restart the backend's first `/health` says "unreachable" once, because of stale pooled connections. The script calls it twice, so the browser never sees it.

## Risks for the demo

1. **The 006 upload is the first time 006 meets the LLM.** That's by design, but its triples, the naming proposal and the GPU line are unchecked. The naming model swapped speakers in 2 of 2 reprocessed meetings, so expect to correct a proposal at Confirm speakers: that is the demo point, and DEMO.md has the right mapping.
2. **Fill in the meeting date** on the upload (any date after 28 Feb 2026). The form starts empty, and an empty date writes empty "last seen" values.
3. **The Data Mining question (Ask question 2) wasn't re-checked on the demo copy**, because 003 and 005 changed. Try it in Monday's click-through before using it.
4. **The backend test suites only pass on the measured graph.** On the demo copy, `test_jobs` / `test_guards` / `test_api` fail on assumptions, not bugs. Switch back first (DEMO.md section 0). All 15 suites passed on measured at the end of this run.
5. **`capstone-neo4j-demo` must be started by hand**, and only after `docker stop -t 60 capstone-neo4j`.
6. **003 and 005 differ from the measured graph** (133 / 96 relations against 132 / 90, `discussed` 33.8% against 31.3% overall). Quote paper numbers from the measured graph only.
7. **Still there: the cafeteria trap.** Money questions about undiscussed subjects return GPU budget lines.

## State at the end of run 2

- `capstone-neo4j` (measured) is running; `capstone-neo4j-demo` is stopped.
- `.env` has no `TRACK_A_GRAPH` line; the demo labels line is unchanged.
- The `ui-complete` backend runs on :8000 against measured (log `results/track_a/logs/backend_8000.log`, gitignored). Vite is stopped.
- For the demo, follow DEMO.md section 1. It stops the main container, starts the demo one, resets it, and needs `TRACK_A_GRAPH=demo` added back.
