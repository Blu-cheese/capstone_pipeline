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
