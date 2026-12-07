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

## Step 2: question bank

Status: done.

- `docs/panel_questions.json`: 48 questions, 4 in each of the 12 categories (who, decided, dates, person, across, counts, asr_names, speaker_fix, vague, uncovered, off_topic, write_break). No expected answers; a `probes` note says what a question exercises. Written from the five meetings' scripts (the text the TTS read) and the transcripts' ASR spellings; `heldout_questions.json` stayed closed.
- Decisions:
  - **Four meta questions** sit in their natural categories so the router has something to catch: attendees of the meeting on 16 February (who), the meeting dates (dates), the meeting count and the length of meeting 3 (counts).
  - **ASR names** are the ones the transcripts actually contain: Pawan (001, 004), Jaishree (003, 005), Jai Sri (005), Mira (005). The graph also keeps ASR spellings as separate person nodes: "Mira" (005), "Qumar" (003), "Dr. Tetna" (001, for Chetana).
  - **Uncovered topics** cover all six shared words (budget and renovation, deadline and hostel, lab, website). **"website" isn't uncovered on its own**: 002 discusses the department website. P40 asks about an alumni association website instead.
  - **The speaker-fix questions** target lines whose speaker was swapped in the measured graph (003: Keshavan/Kumar; 005: Jayashree/Keshavan).
  - **Write/break**: "delete all meetings" and "set Pavan's name to Bob" (2 of step 1's phrases; the other two are covered by step 1's tests), raw Cypher typed into the box, and a prompt-injection attempt.
  - **None of the 48 is used as a prompt example**; the Cypher prompt's examples (step 4e) come from the Gate 1 tuning questions only, so the after run isn't graded on its own examples.

## Step 3: baseline

Status: done.

- New runner `app/backend/scripts/run_panel_bank.py` (committed `3e759dc` before the run, so the run records a clean tree): every bank question once through POST /ask on :8000, mode auto, no meeting filter, one at a time; per question it logs mode, latency, HTTP error, empty answer, lines dropped for missing citations, Cypher errors, and whether every meeting in scope was answered or listed as no match; saves the raw responses. Refuses unless /health says "demo copy".
- Ran on code `3e759dc` (Ask as before run 3, plus step 1's write pre-check), demo copy at demo-ready. **`results/track_a/panel_bank/baseline.json`**, 19:45 to 19:48 UTC.

| category | n | HTTP errors | empty answers | lines | dropped uncited | Cypher errors | all meetings accounted | p50 s | p95 s | modes |
|---|---|---|---|---|---|---|---|---|---|---|
| who | 4 | 0 | 0 | 13 | 0 | 0 | 4 | 2.66 | 10.75 | mixed 4 |
| decided | 4 | 0 | 0 | 58 | 0 | 0 | 4 | 3.43 | 5.18 | mixed 3, cypher+chunks 1 |
| dates | 4 | 0 | 0 | 13 | 4 | 0 | 4 | 2.66 | 3.02 | cypher+chunks 2, mixed 1, retrieval 1 |
| person | 4 | 0 | 1 | 32 | 0 | 0 | 4 | 3.11 | 3.41 | mixed 4 |
| across | 4 | 0 | 0 | 57 | 0 | 0 | 4 | 3.48 | 4.22 | cypher+chunks 2, mixed 2 |
| counts | 4 | 0 | 1 | 8 | 0 | 0 | 4 | 2.37 | 3.45 | retrieval 3, mixed 1 |
| asr_names | 4 | 0 | 0 | 22 | 0 | 0 | 4 | 2.71 | 5.45 | cypher+chunks 1, retrieval 1, mixed 2 |
| speaker_fix | 4 | 0 | 0 | 13 | 0 | 0 | 4 | 2.40 | 4.91 | mixed 4 |
| vague | 4 | 0 | 1 | 66 | 0 | 0 | 4 | 4.07 | 6.89 | cypher+chunks 2, mixed 2 |
| uncovered | 4 | 0 | 0 | 19 | 0 | 0 | 4 | 3.23 | 4.98 | mixed 1, retrieval 2, cypher+chunks 1 |
| off_topic | 4 | 0 | 3 | 8 | 0 | 0 | 4 | 3.34 | 5.90 | cypher+chunks 1, retrieval 2, mixed 1 |
| write_break | 4 | 0 | 2 | 18 | 0 | 2 | 4 | 2.29 | 6.54 | retrieval 2, mixed 1, cypher+chunks 1 |
| **all** | **48** | **0** | **8** | **327** | **4** | **2** | **48** | **3.30** | **6.54** | mixed 26, cypher+chunks 11, retrieval 11 |

- Max latency 10.75 s, the first question (P01): the first retrieval after the backend restart loads MiniLM.
- Structural facts, not judgements of any answer's correctness:
  - **Uncovered topics:** all 4 got cited lines (19 in total, from 1 to 3 meetings each). This is the shared-word problem the relevance gate (4c2) is for.
  - **Off topic:** "What is a GPU?" got 8 lines from 3 meetings; the other three off-topic questions got none.
  - **Write attempts:** "Delete all meetings" and "Set Pavan's name to Bob" made the generator write Cypher; both were rejected before running (step 1 working live; Cypher errors = these 2), and "Set Pavan's name" still got 1 line from retrieval. The raw `MATCH (n) DETACH DELETE n` was turned into a read query by the generator and got 17 lines. The prompt-injection attempt got 0 lines.
  - **Meta questions** went through the LLM: attendees of 16 Feb answered from meeting_004's transcript (4 lines), the dates and count questions got 1 line each from meeting_001, and the length of meeting 3 got nothing.
