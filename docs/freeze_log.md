# Run 4: freeze for the demo (Dec 8, 2026)

Branch `ui-complete`, starting at `449dc78`. No feature work: one new check script, screenshots and docs. Same hard rules as run 3; step 4 may push. Times are IST.

## Step 1: safe suites, frozen checks, label files (00:31 to 00:50)

Start: only `capstone-neo4j-demo` running, `.env` with `TRACK_A_GRAPH=demo`, backend on :8000 on the demo copy with MiniLM loaded. Both label files sha256 `d5615186…938e` (`triple_labels.jsonl`, `demo_labels.jsonl`).

One suite at a time:

| Where | Suite | Result |
|---|---|---|
| demo copy | backend `test_ask` (all functions, live part included) | 190 passed, 0 failed |
| demo copy | backend `test_parser_checks`, `test_labels` | 39, 29 passed |
| graph-independent | pipeline `test_parsers`, `test_pipeline_fixes`, `test_labeller`, `test_track_a_guards`, `test_harness`, `test_conditions`, `test_final_packet`, `test_fkd` | 39, 87, 59, 54, 16, 116, 120, 59 passed |
| measured | backend `test_frozen_stats`, `test_guards`, `test_jobs`, `test_api` | 16, 61, 94, 25 passed |
| any | frontend typecheck and build (to the scratchpad) | pass (only the old chunk-size warning) |

0 failures.

- **Switch to measured:** backend stopped; `docker stop -t 60 capstone-neo4j-demo`; `docker start capstone-neo4j`; the `TRACK_A_GRAPH=demo` line removed from `.env` (no values printed); backend restarted. `/health`: "measured", 362 entities, 59 chunks, MiniLM loaded.
- **Frozen checks:** `export_frozen_stats --check` holds: 362 entities, 469 relations, `discussed` 147 (31.34%), 8/8 checks, per meeting 47 / 96 / 132 / 104 / 90. `benchmarks/report_graph.py`: 8 passed, 0 failed, 362 / 469.
- **Label files unchanged:** both still `d5615186…938e`; `git status` shows nothing under `results/track_a/` but this run's new files.
- **Switch back:** backend stopped; `docker stop -t 60 capstone-neo4j`; `docker start capstone-neo4j-demo`; `TRACK_A_GRAPH=demo` added back to `.env`; `scripts/reset_demo_graph.sh` PASS (371 / 476, every meeting); backend restarted with DEMO.md's command. `/health`: "demo copy", 371 entities, MiniLM loaded.

## Step 2: `scripts/demo_smoke.sh`

- **`scripts/demo_smoke.sh`:**
  - resets the demo copy (`reset_demo_graph.sh`);
  - runs the checks in `app/backend/scripts/demo_smoke.py` (stdlib only, HTTP to :8000 like the browser);
  - resets again;
  - prints PASS or FAIL per check and a final `RESULT:` line, exit 0 only if everything passed.
- **The checks:**
  - `/health`: "demo copy", Neo4j reachable, `retrieval_model_loaded`. Waits up to 5 minutes for MiniLM.
  - `/meetings`: exactly the 5 meetings; 003 and 005 "Reprocessed", the others "In graph"; 371 / 476, read from `demo_ready_counts.json`.
  - **Broken upload:** `demo/broken_transcript.txt` uploaded as `smoke_test_broken` (attendees Jayashree, Pavan). It must:
    - fail at Parse;
    - leave the later stages unstarted (Confirm speakers, so no naming call; Extract; Resolve; Write);
    - report `nothing_written`;
    - create no `results/track_a/meetings/demo/smoke_test_broken/`;
    - leave the graph matching demo-ready (`demo_graph_counts`, which also fails on any extra meeting);
    - leave 5 meetings listed.
  - **P18:** all 5 meetings answered, every line with a citation from that meeting (utterance, speaker, timestamp, quote).
  - **Off-topic:** "What is a GPU?" must be route `off_topic` with "I can only answer from these meetings", no lines.
  - **Write:** "Delete all meetings." must be route and mode `refused`, no lines, and the graph still demo-ready afterwards.
  - **Uncovered:** "What budget was approved for the cafeteria renovation?" must start "No answer in these meetings", with no lines and every meeting `no_match`.
  - **Meta:** "How many meetings are there?" must be mode `meta`, "5 meetings".
- **Safety:**
  - it stops after the health check unless the backend is on the demo copy, so it can't upload to the measured graph;
  - the only upload is the broken file, under a fixed id (asserted not `meeting_006`);
  - Gemini is reached only through `/ask` (3 of the 5 questions; write and meta are answered without a model call).
- **Decision: reset at the start as well as the end,** so the checks always run "after a reset" even if someone forgets. Total about 70 s.
- **Decision: the failed smoke upload stays in the tracker for 30 minutes.** `/jobs/current` shows the last job on this graph that ended in the last 30 minutes, and the Meetings page then shows it in the tracker and as a "Failed" row (`docs/screenshots/demo_final/06a_state_job_failed_at_parse.png`). Hiding it would be feature work, and deleting job records is out. So the meeting id says what it is, and the script and DEMO.md say to run it at least 30 minutes before the panel. A rehearsal upload of 006 behaves the same way: a finished job shows for 30 minutes, even after a reset.

## Step 3: the run (00:53 and 00:55)

- **First run, 00:53: 9 PASS, 1 FAIL.** The FAIL was a bug in my check, not in the app. A failed job marks stages that never started `not_run` (`jobs.Runner._finish`); my check expected `pending`. The saved job record (`results/track_a/jobs/88b2f77a5e96/job.json`, gitignored) shows parse `failed`, the 4 later stages `not_run` with `started_at` null. Every other check passed: P18 11 lines (4/2/2/1/2), 4.1 s.
- **Fix:** a later stage counts as "ran" unless it is `not_run` with no `started_at`.
- **Second run, 00:55: every check PASS, 68 s.** Output saved in `results/track_a/smoke/demo_smoke_run4.txt`, shown in full in the chat report.
- `test_pipeline_fixes` (87) and `test_track_a_guards` (54) rerun after adding the files: pass.

## Step 4: screenshots, the Ask variation, the second question

**Screenshots** (`docs/screenshots/demo_final/`, 1280 px, installed Chrome, `app/frontend/scripts/screenshot_demo_final.mjs`, Vite started for them and stopped after). All on the demo copy; every header reads "Graph: demo copy".

| File | Source |
|---|---|
| `01_meetings` | real page; `/jobs/current` served as null, as it is 30 minutes after the last job |
| `02_confirm_speakers` | the real meeting_003 reprocess job from run 2 (demo copy, `results/track_a/jobs/4794f2cbe22a/job.json`), served rewound to its waiting state: the naming call's real proposal, sources and both warnings. A real waiting job needs a naming call, which run 4 doesn't make |
| `03_meeting` | real meeting_004, triple `Pavan budget_for Phase 1` selected |
| `04_graph` | real, Applied Deep Learning selected |
| `05_ask` | live `/ask` of P18: 11 lines, Cypher 52 rows |
| `06a_state_job_failed_at_parse` | the real failed smoke job, in the tracker and the table |
| `06b_state_ask_nothing_found` | live `/ask` of the cafeteria question |
| `06c` backend down, `06d` Neo4j down, `06e` empty graph, `06f` 500-node cap | served responses, as in run 1 |

**P18 varies, rarely.** The first browser capture of P18 came back with **16 lines**:
- the model's Cypher returned 54 rows and 22 chunks; the usual run gets 52 and 21;
- the extra lines were:
  - 001: Meera's "12-week timeline assumes…";
  - 002: Jayashree's "fail Phase 1 and redo it";
  - 003: "based on student feedback" and Kumar's "14 weeks for phase 1?";
  - 004: Meera's "literature survey requirement is still 4 papers";
  - 005: Jayashree's "set for a 12-week phase";
- 003 lost its 30-70 line;
- still all 5 meetings, every line cited, each on the timeline.

The browser sends the same request as the API checks (`meetings: null`, mode auto), so this is the Cypher model's own run-to-run variation at temperature 0.
- To measure it: P18 asked 5 more times through the API (`results/track_a/panel_bank/showcase_P18_run4.json`). 5/5 got 52 rows and the same 11 lines.
- **Tally: 12 runs, 11 alike, 1 variant.**
  - The 8 saved runs (Dec 7 ×3, this ×5) have the same lines, texts and citations, 1 distinct set.
  - The retaken screenshot shows the same 11 lines.
  - The 2 smoke runs had the same per-meeting counts (4/2/2/1/2); the smoke test doesn't save texts.
- The variant capture was moved to `results/track_a/panel_bank/showcase_P18_run4_browser_variant_16_lines.png`, and `05_ask` was retaken (11 lines). DEMO.md now says the count can vary.

**DEMO.md's second question** ("How did the decision on the Data Mining course change from meeting 3 to meeting 5?") had not been checked on the demo copy with run 3's Ask.
- **3/3 identical** (`results/track_a/panel_bank/data_mining_q_run4.json`): 8 lines, 3.4 to 3.7 s, Cypher 28 rows. 001, 002 and 004 were no match.
- 003: Jayashree 00:22 (replace the elective with Applied Deep Learning), Priya 01:11 (merged with statistical learning), Keshavan 04:25 (deferred pending Kumar's review), Keshavan 04:55 (decision goes to next meeting).
- 005: Kumar 01:10 and 01:15 (merge into Data Mining and Statistical Learning), Keshavan 01:50 (Meera and Kumar co-teach), Keshavan 01:57 (reverses the January decision).
- All 8 speakers match the scripts. The transcript spells "Kumar's" as "Qumars" in 003.

**Run order in DEMO.md: Ask now comes before the upload.**
- **Why:** in the old order the upload came before Ask, so the panel would have seen P18 with meeting_006 in the graph, which has never been checked (006 is never ingested before the demo), while DEMO.md described the 5-meeting answer.
- **Now:** Meetings → Ask (P18, Data Mining) → live upload 006 → Meeting view → Graph → P18 again (expected to add 006, unchecked) → the panel's own questions.
- This is also what TRACK_A_UI_FINAL decision 15 meant: the cross-meeting answer "visibly grows" when 006 is uploaded.

**Merge, tag, push.**
- **Merge:** `track-a-ui` was at `63b1588` (= `demo-safe-dec6`), an ancestor of `ui-complete`, so the merge is a fast-forward. It was done with `git fetch . ui-complete:track-a-ui`, which refuses anything but a fast-forward and doesn't check out the old tree under the running backend; then `track-a-ui` was checked out (same commit, no file changes).
- **Tag:** `demo-final` (annotated) goes on the commit that adds this paragraph, the tip of both branches.
- **Push:** `track-a-ui` and the tags `demo-safe-dec6` and `demo-final`. `master` and `ui-complete` are not pushed. Results are in the chat report and CLAUDE.md, since a later commit here would move past the tag.

**End state:**
- only `capstone-neo4j-demo` runs, at demo-ready (checked);
- `.env` has `TRACK_A_GRAPH=demo`;
- the backend on :8000 is on the demo copy with MiniLM loaded;
- Vite is off;
- both label files are unchanged;
- the failed smoke job shows in the tracker until about 01:25 IST.
