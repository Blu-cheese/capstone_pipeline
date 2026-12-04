# Autonomous run log (2026-12-04)

Repo: `capstone_pipeline`, branch `track-a-ui` (Phases 1 to 4), then `demo-fixes` (Phases 5 and 6).
CLAUDE.md lives in the docs repo `capstone_project` (branch `main`, no remote).

## Phase 0: decisions agreed before "go"

- **Phase 4 skipped.** `results/track_a/heldout_questions.json` has 20 questions. All 5 commits that touched it (`999dec4`, `495108d`, `812dd66`, `06b7234`, `bddc404`) carry a `Co-Authored-By: Claude` trailer, so it counts as committed by Claude. Adithya's answer: skip Phase 4 and log why. The conditional alternative in the answer ("only if humans wrote the questions") was not invoked: nothing in the repo shows a human wrote them, so the safer reading is skip.
- **Demo labels path goes in `capstone_pipeline/.env`.** The backend's `main.py` loads `.env` before importing `config`. The key is checked by name only, never printed, and no duplicate is added. The restart shell must not have `TRACK_A_LABELS_FILE` set. CLAUDE.md gets a line saying the override must be removed before any real labelling.
- **Facts-only precision uses LABEL_RULES.md's definition.** It also counts `direction_inverted`, `overloaded_relation` and `wrong_entity_type` rows as correct; the rules win over the run prompt. Note in the numbers file that it currently equals the wrong_entity_type-only count.
- **Phase 5 frontend checks** are typecheck, build and screenshots. No dependency is added to the project. If screenshots need Playwright, install it outside the repo or skip and log.
- **Push all** local `track-a-ui` commits; list every pushed commit here first. The CLAUDE.md commit stays local (docs repo has no remote).
- **Locked files** (read only): `label_sheet.csv`, `label_selfcheck.csv`, `triple_labels.jsonl`, `LABEL_RULES.md`, `label_calibration_examples.csv`, `labels_summary.json`. `selfcheck_result.md` may be edited in Phase 1.1 only.

## Phase 1: close out the labels

Started 2026-12-04.
- 1.1 `selfcheck_result.md`: the result line said "9 of 10 match the first pass" without saying when. Added that it was measured before t013 was changed (today's files would give 10/10). Agreement recorded: **9 of 10**.
- 1.2 `results/track_a/labels_final_numbers.md`: from `triple_labels.jsonl` (31 records, 30 latest per triple, all in sample, 1 annotator).
  - strict 14/30 = 0.467 [0.302, 0.639]
  - facts-only (LABEL_RULES definition) 16/30 = 0.533 [0.361, 0.698], equal to the wrong_entity_type-only count today
  - errors: wrong_relation 8, speaker_misattribution 6, wrong_entity_type 2
  - discussed 9 (6 correct), assigned_to 5 (1 correct)
  - Strict matches `labels_summary.json`.
  - Decision: a first draft claimed the assigned_to errors were "giver vs doer" role errors. I checked the notes: all three have a person or committee as the object. Corrected before commit.
- 1.3 CLAUDE.md §6b and §10 updated (docs repo; committed at the end of Phase 1, after the `.env` step, so the override line describes something real).
- sha256 of `triple_labels.jsonl` at Phase 1 start: `d5615186db9ca981f54baa42573ae07c9e7dedc8e9e72425b1da20e85274938e`
- 1.4 Phase 1 commit `abde36a`. Commits pushed to `origin/track-a-ui` (listed before the push, `origin/track-a-ui..track-a-ui`):
  - `abde36a` Track A: final label numbers (strict 14/30, facts-only 16/30); self-check wording
  - `0684bbf` Track A: adopt self-check label for meeting_003:t013 (precision 14/30)
  - `736f1f6` Track A: self-check relabelled, 9/10 judgements match the first pass
  - `0bd98c3` Track A: blank 10-triple self-check sheet, drawn and committed before relabelling
  - `713ea57` Track A: 30 sampled triples labelled (single annotator)
  - `5d24cdd` DEMO.md: stop Neo4j with -t 60; fix for Docker Desktop's half-quit 500 error
- 1.5 Demo labels path:
  - `results/track_a/demo_labels.jsonl` copied from `triple_labels.jsonl` (byte-identical) and added to `.gitignore`.
  - `.env` had no `TRACK_A_LABELS_FILE` key (checked by name, count 0). One line appended with the absolute demo path. `.env` is gitignored and was never printed or committed.
  - Backend restarted: old pid 999 killed (exit 143 = SIGTERM, expected). New pid 29766 started 11:53:40, after the `.env` change at 11:53:25, from a shell with `TRACK_A_LABELS_FILE` unset (`env -u`). The variable is absent from the process launch env.
  - `config.TRIPLE_LABELS` resolves to `.../results/track_a/demo_labels.jsonl` under the same `.env`. Nothing posted; `/labels/summary` reads 14/30.
  - The backend has no startup log line for the labels path, so "uses the demo path" rests on the config resolution plus the launch env, not on a log line.
  - **sha256 of `triple_labels.jsonl` (Phase 1 end): `d5615186db9ca981f54baa42573ae07c9e7dedc8e9e72425b1da20e85274938e`**
- Commits: `abde36a` (numbers + self-check wording, pushed), `a33f106` (gitignore + log, local), docs repo `d1beaf4` (CLAUDE.md, local).

### Phase 1 report
- Phase 1: **done**.
- Produced: `labels_final_numbers.md`, self-check wording fix, CLAUDE.md §6b/§10 (`d1beaf4`, docs repo), demo labels copy + `.env` override. Commits `abde36a` (pushed with 5 earlier commits, `e0e96fe..abde36a`), `a33f106` (local).
- Numbers: strict 14/30 = 0.467 [0.302, 0.639]; facts-only 16/30 = 0.533 [0.361, 0.698]; wrong_relation 8, speaker_misattribution 6, wrong_entity_type 2; discussed 6/9 correct, assigned_to 1/5. Self-check 9/10.
- Blocked or skipped: nothing.
- Before Tuesday: the `.env` line now sends all backend label writes to `demo_labels.jsonl`. Remove it before any real labelling.

## Phase 2: reports

Started 2026-12-04.
- 2.1 `docs/ui_status.md`:
  - Gates 1 and 2 done, except §2.2 jobs (not started, cut). Meetings screen partly done (upload disabled); Meeting view, Graph and Ask done.
  - Gate 3: demo script and screenshots done; fresh-meeting test not started; report numbers partly done (stale on labels); recap stale; Adithya's clean-start run not recorded.
  - Live checks: all 4 screens with real data; backend-down (Vite to an unused port 8999) and Neo4j-down (a second backend on 8001 with `NEO4J_URI=bolt://127.0.0.1:1`) on all 4 screens, none blank. Empty-graph not re-checked live (needs an empty DB).
  - No demo-breaking UI bug found.
- Decision: skipped backend `test_ask::test_live_generated_write_is_rejected` (2 checks). It sends a `CREATE` to the real Neo4j and relies on the read transaction rejecting it. Ran the other 11 functions in process without editing the file.
- Decision: the frontend build went to a scratch folder (`vite build --outDir`), because `app/frontend/dist/` isn't gitignored.
- Decision: the Ask screen was captured as a plain page load (`--state live`). The script's `ask` shot submits a real question, which would be a Gemini call.
- Tests (one suite at a time): 651 checks, 0 failed, 2 skipped. Frontend typecheck and build pass. Label files hash-checked unchanged after the backend tests.
- Incident: a `git grep` over every results JSON ran into the 120 s limit and was moved to the background while the heavy tests ran, breaking one-heavy-job-at-a-time. Stopped it with TaskStop and searched Markdown only.
- 2.2 `results/track_a/effort_stats.md`: cloc 2.12 installed with brew. 16,295 code lines in 88 files: pipeline 2,686, backend 1,652, frontend 1,597, Track B 7,344, tests 3,016. Track B is in the same repo (`continual/`). Commits: pipeline 93 (89 with a Claude co-author trailer), docs repo 23 (23).
- 2.3 `docs/before_after.md` plus `demo/broken_transcript.txt`.
  - Decision: the original Aug 30 `Speaker N:` minimal input now parses (2 utterances, no error), so it can't show a ParseError.
  - The demo file is the Gate 1 mixed-layout input (fixture F). On Gate 1 code it silently dropped both `Speaker N:` lines; it now raises `ParseError: broken_transcript.txt: only 2 of 3 lines (67%) parsed as a labelled speaker turn, need at least 90%` (reason `low_parse_fraction`).
  - Name-variant "before" isn't traceable (pre-resolution names never saved).
  - The GPU before/after quotes the saved scoring (`gpu_check_summary.json`). It doesn't score anything new.
- Phase 2 commit: `cf1c279` (local).

### Phase 2 report
- Phase 2: **done**.
- Produced: `docs/ui_status.md`, `results/track_a/effort_stats.md`, `docs/before_after.md`, `demo/broken_transcript.txt` (`cf1c279`).
- Tests: 651 checks pass, 0 fail, 2 skipped (a write probe against the real Neo4j). Frontend typecheck and build pass. All 4 screens render live, and the backend-down and Neo4j-down states work. **No demo-breaking UI bug.**
- 16,295 lines of code (pipeline 2,686 / backend 1,652 / frontend 1,597 / Track B 7,344 / tests 3,016). 89 of 93 pipeline commits carry a Claude co-author trailer.
- Not traceable: the name-variant "before" count. The original Aug 30 parser input no longer fails, so the demo file uses the Gate 1 mixed-layout case.
- Before Tuesday: `REPORT_NUMBERS.md` and `RECAP_TRACK_A_UI.md` still say "not labelled". Gate 3 item 2 (fresh meeting) and your clean-start demo run aren't recorded.

## Phase 3: GPU answer prep

Started 2026-12-04.
- Found the Gate 1 wording in the repo: "What GPU prices were mentioned across all meetings?" (`GATE1_REPORT.md` §4; also the `question` field of `gpu_check_summary.json`).
- Checked the answer path is unchanged since `047358b` (`ask.py`, `query.py` and the config values: Flash-Lite, temperature 0, floor 0.30, top-k 5). Only the labels path and the error-state timeouts changed since.
- **One** `POST /ask` at 2026-12-04T06:42:44Z: HTTP 200, 4.9 s, mode `cypher+chunks`, 10 lines, 0 dropped, 003 and 005 no match. Full JSON in `results/track_a/gpu_answer_now.json`.
- `docs/gpu_check.md`: 10 rupee amounts, each with its citation, the `.srt` cue and the matching script sentence (same speaker in all 10). Flagged: 004 "1.12 lakhs" and "1.9 lakhs" (cited lines say "locks").
  - Also noted: "phase to" for "phase two"; "locks" appears 3 times, all in meeting_004.
  - The "checked by Adithya" column is left blank. Nothing scored.
- Added the "now" row to `docs/before_after.md`.
- Phase 3 commit: `83786c1` (local).

### Phase 3 report
- Phase 3: **done**.
- Produced: `results/track_a/gpu_answer_now.json`, `docs/gpu_check.md`, and the "now" row in `docs/before_after.md` (`83786c1`).
- One Gemini-backed `/ask` call. 10 lines, mode `cypher+chunks`, 003 and 005 no match. All 10 amounts trace to a transcript cue and a script sentence. 2 flagged (004 "locks").
- Nothing blocked.
- Before Tuesday: fill the "checked by Adithya" column in `docs/gpu_check.md`.

## Phase 4: held-out QA

**Skipped**, as decided in Phase 0. `results/track_a/heldout_questions.json` (20 questions) was committed in 5 commits (`999dec4`, `495108d`, `812dd66`, `06b7234`, `bddc404`), all with a `Co-Authored-By: Claude` trailer, so it isn't a team-member-committed file. Nothing in the repo shows humans wrote the questions and expected answers, so the conditional alternative was not invoked. No questions were run, nothing was scored, and no commit was made.

### Phase 4 report
- Phase 4: **skipped**.
- Produced: nothing.
- Why: the only held-out file is co-authored by Claude in every commit (rule: committed by a team member, not by Claude).
- Before Tuesday: if you or the team wrote those 20 questions and answers, say so and run them yourself (3 runs at temperature 0, headline over 19, H19 in a footnote).

## Phase 5: demo fixes (branch `demo-fixes`)

Started 2026-12-04.
- Branch `demo-fixes` created off `track-a-ui` at `83786c1`.
- **Phase 2 flagged no demo-breaking UI bug, so no fix was made and no code changed.** Before concluding that, the one case Phase 2 hadn't covered was checked: a failure in the middle of a session, after the page has loaded with data (Phase 2 tested page loads with the service already down).
  - **Backend dies mid-session:** a test backend on 8001 behind Vite on 5174. Each of the 4 screens loaded with data, the backend was killed, and the page was read after 12.5 s (past the 10 s health poll), then the backend was restarted and the page read again.
    - All 4 screens: "The backend is not reachable", header "Backend: unreachable", never blank.
    - All 4 recovered their full content without a click (same character count as before), with no page errors.
  - **Neo4j dies mid-session:** a test backend on 8001 with `NEO4J_URI=bolt://127.0.0.1:7688`, through a throwaway TCP forwarder (scratchpad) to the real 7687. Only the forwarder was killed and restarted; the real container was never stopped.
    - All 4 screens: "Neo4j is not reachable", header "Neo4j: unreachable", never blank.
    - All recovered on their own, with no page errors.
  - The check scripts and the forwarder live in the scratchpad, not the repo; no dependency was added (they use the existing `playwright-core` and the installed Chrome). No label buttons were clicked and nothing was submitted to Ask. All test servers were stopped afterwards; the real backend (8000) and `capstone-neo4j` were untouched.
- Demo risks that stay open, with no fix inside the rules:
  - The cafeteria trap (changing it means changing what `/ask` answers or its prompts, forbidden by the hard rules).
  - The speaker swaps (frozen graph).
  - The wrong Data Mining fact (frozen graph).
  - Gemini or network outages (Ask already shows "could not be answered").
  - The operational items in `docs/ui_status.md`.
  - No over-150-line or pipeline-touching fix was attempted, so there's no proposed plan to write up.
- Phase 5 commit: `0823bf9` (local, `demo-fixes`, not pushed).

### Phase 5 report
- Phase 5: **done, with no fixes needed**.
- Produced: branch `demo-fixes` with one log commit (`0823bf9`), no code changes.
- Checks: all 4 screens work on real data. On a backend or Neo4j failure, at page load (Phase 2) or mid-session (here), every screen shows an error state, never blank, and recovers on its own.
- Nothing blocked. Open risks are outside the rules (cafeteria trap, speaker swaps, Data Mining fact) or operational.
- Before Tuesday: warm up with the GPU question before the panel, and keep the cafeteria question and who-said-what in 003/005 out of the demo.

## Phase 6: integrity check and report

Started 2026-12-04.
- Frozen stats check (end of run): 362 / 469, `discussed` 147/469 = 31.34%, 8/8, by meeting 47/96/132/104/90. Holds.
- sha256 of `triple_labels.jsonl` at the end: `d5615186db9ca981f54baa42573ae07c9e7dedc8e9e72425b1da20e85274938e`, the same as in Phase 1. `demo_labels.jsonl` is identical. No locked label file changed since `0684bbf`.
- Backend left running: pid 29766 on 8000, `TRACK_A_LABELS_FILE` absent from its launch env, 1 line in `.env` (the demo path). `/labels/summary` reads 14/30.
- `docs/autorun_report.md` written and committed on `demo-fixes`.

### Phase 6 report
- Phase 6: **done**. Integrity check passed: the graph is frozen and the labels hash is unchanged.
- Produced: `docs/autorun_report.md` (committed on `demo-fixes`).
- Final numbers: strict 14/30 = 0.467 [0.302, 0.639]; facts-only 16/30 = 0.533.
- Nothing blocked. Phase 4 was skipped (Claude-co-authored held-out file).
- Before Tuesday: GPU hand check, the held-out QA decision, remove the `.env` override before real labelling, the stale REPORT_NUMBERS and recap, push and merge decisions.
