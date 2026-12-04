# Effort stats (code written for this project)

**16,295 lines of code across 88 files**, counted with `cloc` 2.12 on 2026-12-04 over the files git tracks in `capstone_pipeline` (branch `track-a-ui` at `a33f106`, which contains all of `master`). The Track B harness is in this same repo (`continual/`), not in a separate one.

## Lines of code by part

"Code" excludes blank lines and comments. cloc skips empty `__init__.py` files, so its file counts are lower than the number of files listed.

| Part | Files listed | Code | Comment | Blank | Languages |
|---|---|---|---|---|---|
| Track A pipeline | 20 | 2,686 | 1,240 | 769 | Python 2,555, shell 131 |
| Track A backend (`app/backend/`, not tests) | 23 | 1,652 | 341 | 379 | Python |
| Track A frontend (`app/frontend/`) | 12 | 1,597 | 38 | 102 | TypeScript 1,350, CSS 159, JavaScript 76, HTML 12 |
| Track B harness | 27 | 7,344 | 1,623 | 1,415 | Python |
| Tests (`tests/`, `app/backend/tests/`) | 15 | 3,016 | 420 | 626 | Python |
| **Total** | **97 (88 counted)** | **16,295** | **3,662** | **3,291** | |

Each code file is in exactly one part; the script checked for none left over and none double-counted.

- **Track A pipeline:**
  - `pipeline.py`, `query.py`, `pipeline_stats.py`, `run_full_pipeline.sh`;
  - `extractors/`, `graph/`, `utils/`;
  - in `preprocessing/`: `transcript_parser`, `chunking`, `entity_resolution`, `speaker_naming`;
  - `benchmarks/report_graph.py` and `report_qa.py`;
  - `test_scripts/generate_audio.py`.
  - `utils/` (the `.env` loader and model defaults) is shared with Track B and counted here once.
- **Backend:** the FastAPI app and `app/backend/scripts/`.
- **Frontend:** `src/`, `scripts/screenshot.mjs`, `index.html`, `vite.config.ts`.
- **Track B:** `continual/`, `labeling/`, `preprocessing/ami_parser.py`, `preprocessing/dialogre_parser.py`, `benchmarks/report_cl.py`.

## Excluded

- **Third-party code:**
  - `whisper-diarization/` is a separate clone of `MahmoudAshraf97/whisper-diarization`, with 101 upstream commits by its authors;
  - `app/frontend/node_modules/`;
  - the virtual environments (`venv/`, `app/backend/venv/`);
  - the DHGAT fork (`Blu-cheese/capstone_dialouge-re`), which is a different repo and not on the Track A or B path.
- **Untracked files:** any file git doesn't track.
- **Data and generated files:**
  - `results/`, `data/`, `output/`, `test_data/`;
  - the meeting scripts in `test_scripts/*.txt`;
  - `package-lock.json`, `tsconfig.json`, `package.json`, the requirements and constraints files;
  - fonts and images.
- **Documentation:** Markdown (reports, specs, recaps) is not counted as code.
- **Copied-code check:** I grepped the counted files for copyright and licence lines and "adapted / taken / copied from". The only hits were in prose (`continual/eval_sets.py:15`, `extractors/llm_extractor.py:90`), not copied code. That's a marker search, not a line-by-line provenance audit.

## Commits

| Repo | Commits | With a `Co-Authored-By: Claude` trailer |
|---|---|---|
| `capstone_pipeline` (all branches; `track-a-ui` holds all 93) | 93 (58 on `master`, 35 only on `track-a-ui`) | 89 |
| `capstone_project` (docs repo) | 23 | 23 |

Authorship as git records it: 92 commits by Blu-cheese and 1 by "adithya shetty" in `capstone_pipeline`, and 23 by Blu-cheese in the docs repo. The trailer count says only that Claude was credited as co-author on those commits; it doesn't measure how much of each was AI-written.

## Tests per suite (run 2026-12-04, one at a time)

| Suite | Checks | Result |
|---|---|---|
| backend `test_parser_checks` | 39 | pass |
| backend `test_frozen_stats` | 16 | pass |
| backend `test_ask` | 46 of 48 | pass (`test_live_generated_write_is_rejected`, 2 checks, skipped: it sends a `CREATE` to the real Neo4j) |
| backend `test_labels` | 29 | pass |
| backend `test_api` | 25 | pass |
| `tests/test_parsers` | 39 | pass |
| `tests/test_pipeline_fixes` | 87 | pass |
| `tests/test_harness` | 16 | pass |
| `tests/test_labeller` | 59 | pass |
| `tests/test_fkd` | 59 | pass |
| `tests/test_conditions` | 116 | pass |
| `tests/test_final_packet` | 120 | pass |
| **Total** | **651 run, 0 failed, 2 skipped** | |
| frontend `tsc --noEmit` and `vite build` | — | pass (no unit-test runner) |
