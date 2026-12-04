# Autonomous run report (2026-12-04)

**Integrity check passed:**
- Frozen graph: 362 entities, 469 relations, `discussed` 147/469 = 31.34%, 8/8 checks (`export_frozen_stats --check`, end of run).
- `triple_labels.jsonl` sha256 is `d5615186db9ca981f54baa42573ae07c9e7dedc8e9e72425b1da20e85274938e`, the same as recorded in Phase 1.
- No locked label file changed since `0684bbf`.

The full step-by-step log is in `docs/autorun_log.md`.

## Phases

| Phase | Status | Commits | Why |
|---|---|---|---|
| 1. Close out the labels | **done** | `abde36a` (pushed), `a33f106`; docs repo `d1beaf4` (CLAUDE.md) | Label numbers computed, self-check wording fixed, CLAUDE.md §6b/§10 updated, demo labels path set |
| 2. Reports | **done** | `cf1c279` | `docs/ui_status.md`, `results/track_a/effort_stats.md`, `docs/before_after.md`, `demo/broken_transcript.txt` |
| 3. GPU answer prep | **done** | `83786c1` | One `/ask` call; `gpu_answer_now.json`; hand-check sheet `docs/gpu_check.md` |
| 4. Held-out QA | **skipped** | none | Every commit of `heldout_questions.json` has a Claude co-author trailer, so it isn't a team-committed file (your Phase 0 answer). Nothing run, nothing scored |
| 5. Demo fixes (`demo-fixes`) | **done, no fixes needed** | `0823bf9` (log only) | Phase 2 found no demo-breaking UI bug. Mid-session backend and Neo4j failures checked on all 4 screens: error state, never blank, recovers on its own |
| 6. Integrity check and report | **done** | this report's commit on `demo-fixes` | |

**The one push:** `origin/track-a-ui` `e0e96fe..abde36a`, 6 commits (`5d24cdd`, `713ea57`, `0bd98c3`, `736f1f6`, `0684bbf`, `abde36a`), listed in the log before pushing. Nothing else was pushed:
- `track-a-ui` has 3 local commits past origin: `a33f106`, `cf1c279`, `83786c1`;
- `demo-fixes` is local only;
- the docs repo has no remote.

## Final label numbers (30-triple sample, one annotator)

| | Value |
|---|---|
| Strict precision | **14/30 = 0.467**, Wilson 95% [0.302, 0.639] |
| Facts-only precision (`LABEL_RULES.md` definition) | 16/30 = 0.533 [0.361, 0.698]. Equals the wrong_entity_type-only count today |
| Error types | wrong_relation 8, speaker_misattribution 6, wrong_entity_type 2, all others 0 |
| `discussed` | 9 in sample, 6 correct |
| `assigned_to` | 5 in sample, 1 correct |
| Self-check (10 rows, blind) | 9/10 matched the first pass. The one change (t013) took precision from 15/30 to 14/30 |

Source: `results/track_a/labels_final_numbers.md`.

## Other results

- **Tests:** 651 checks run, 0 failed. Skipped 2 checks (`test_ask::test_live_generated_write_is_rejected`, because it sends a `CREATE` to the real Neo4j). Frontend typecheck and build pass.
- **Code:** 16,295 lines: pipeline 2,686, backend 1,652, frontend 1,597, Track B 7,344, tests 3,016. 89 of 93 pipeline commits and 23 of 23 docs commits carry a Claude co-author trailer.
- **GPU answer now:**
  - 10 lines in mode `cypher+chunks`, with 003 and 005 no match.
  - All 10 amounts trace to a transcript cue and a script sentence.
  - 2 are flagged: meeting_004's "1.12 lakhs" and "1.9 lakhs", where the cited lines say "locks".
  - Not scored.
- **Parser demo:** `demo/broken_transcript.txt` raises `ParseError: … only 2 of 3 lines (67%) parsed as a labelled speaker turn, need at least 90%`. The original Aug 30 `Speaker N:` input now parses, so it couldn't be the demo file.

## Demo risks still open

1. **Cafeteria trap:** money questions about undiscussed subjects return GPU-lab figures. It can't be fixed inside the rules. Keep it out of the demo.
2. **Speaker swaps** in meetings 003 and 005: 69 of 469 triples. Avoid who-said-what questions there.
3. **The wrong Data Mining fact** ("replaced by statistical learning"). DEMO.md scripts the answer.
4. **Gemini or network outage:** Ask shows "could not be answered"; the other screens work.
5. **First Ask takes about 8 s** (MiniLM load): warm up with the GPU question.
6. **Docker Desktop half-quit** (500 errors), the OTel containers' memory, and stopping Neo4j only with `-t 60`.
7. **Stale documents:** `REPORT_NUMBERS.md` and `RECAP_TRACK_A_UI.md` still say "not labelled".

## What needs you, in order

1. **Hand-check the GPU answer:** fill "checked by Adithya" in `docs/gpu_check.md`, especially rows 7 and 9 ("locks").
2. **Held-out QA:** if the team wrote `heldout_questions.json`, run it yourself (3× at temperature 0, headline over 19, H19 in a footnote). Otherwise write and commit a team set first.
3. **Remove `TRACK_A_LABELS_FILE` from `capstone_pipeline/.env` before any real labelling.** The backend now writes label clicks to `demo_labels.jsonl`.
4. **Refresh the stale numbers:** regenerate `results/track_a/REPORT_NUMBERS.md` and update the Numbers table in `RECAP_TRACK_A_UI.md`. While the `.env` override is set, the script reads `demo_labels.jsonl`, which is identical to the real file today.
5. **Git:**
   - push `a33f106`, `cf1c279`, `83786c1` on `track-a-ui` if you want them on GitHub;
   - decide whether `demo-fixes` is worth keeping (it holds only the log and this report);
   - merge `track-a-ui` into `master`;
   - give the docs repo a remote (it holds `d1beaf4`).
6. **Gate 3 leftovers:** the fresh-meeting test (needs the upload/jobs path, not built) and a recorded clean-start demo run.
7. **Optional:** a second annotator on the 30 triples, for Cohen's kappa.

## State left behind

- The backend runs on port 8000 (pid 29766) and writes labels to `results/track_a/demo_labels.jsonl` through `.env`.
- `capstone-neo4j` is up and was never stopped.
- No test servers are left running.
- Not touched: the untracked `results/report_figs/F3_tolerance_curve_300dpi.png` (`capstone_pipeline`) and `CAPSTONE_CONTEXT.md` (docs repo), which were there before the run.
