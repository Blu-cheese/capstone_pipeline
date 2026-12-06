# Run 3 log: Ask robust to the panel's own questions

Run 3 of `docs/TRACK_A_UI_FINAL.md` section 7, with the additions pasted on 7 Dec 2026 (48 questions, a router, the union, the relevance gate, timeouts). Branch `ui-complete`, starting at `7955073`. Adithya isn't watching: decisions are logged here and the safer option is taken. If this run stops partway: "Read docs/ask_robustness_log.md and continue from the last unfinished step, same rules."

## Precondition and setup

Status: done.

- Run 2 finished: `docs/reprocess_report.md` committed (`39cbe3e`), `~/capstone_dumps/neo4j_demo_ready_20261206.dump` present, `scripts/reset_demo_graph.sh` tracked.
- `docker stop -t 60 capstone-neo4j`; `docker start capstone-neo4j-demo`; `TRACK_A_GRAPH=demo` added to `.env`; `scripts/reset_demo_graph.sh` PASS (371 / 476); the `ui-complete` backend restarted on :8000 with DEMO.md's command. `/health`: "demo copy", 371 entities, 59 chunks. Only `capstone-neo4j-demo` runs. Label files: both sha256 `d5615186…`.

## Step 1: read only

Status: done.

- `query.write_clause()`: blanks string literals, backticked names and comments, then looks for CREATE, MERGE, DELETE, DETACH, SET, REMOVE, DROP, FOREACH, LOAD CSV, CALL … IN TRANSACTIONS, PERIODIC COMMIT and admin words (ALTER, GRANT, REVOKE, DENY, RENAME) as whole words; any `CALL` of a procedure outside a short read-only list (db.labels, db.index.vector.queryNodes, …) counts as a write. `CALL { … }` subqueries are allowed (a write inside is caught by the words).
- `run_cypher` checks it **before** the query reaches Neo4j and returns an error row marked `rejected_write`; the READ session and managed read transaction stay as the second line of defence. `run_query` stops at a rejected write: no repair or broaden call, so a write can't be "repaired" into a read. The question carries on without graph rows. `ask.py` reports `fallback_reason: "write_rejected"` and `cypher.rejected_write: true`.
- Decision: the check lives in `query.py`, which the CLI shares, so the CLI is protected too. Its behaviour changes only for queries with a write clause (which Neo4j's read transaction already refused).
- Tests (`test_ask`): `test_write_clause_precheck` (the four phrases as Cypher, 9 more write forms, 6 reads that contain write words); `test_run_query_stops_at_a_write` (a fake graph whose driver fails if touched: one attempt, one LLM call); `test_live_generated_write_is_rejected` **re-enabled**, and it now runs only when the config is the demo copy (skips otherwise): the four phrases plus the old `CREATE` probe through POST /ask with the generator faked to return the write; all rejected before running, no repair, every meeting answered or no match; demo copy counts (entities, edges, chunks, all nodes) identical before and after; `demo_graph_counts` PASS afterwards. `test_ask` 94 passed (was 46 on 11 of 12 functions); `test_pipeline_fixes` passes.
