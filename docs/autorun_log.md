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
