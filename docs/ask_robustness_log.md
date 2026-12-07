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

## Step 4: the union (design and decisions; results below when run)

Status: built, tests pass; live smoke and commit next.

- **a. Router** (`app/backend/ask_router.py`, no LLM, before anything else):
  - **refused**: an imperative write verb at the start (delete, remove, drop, add, create, set, update, change, rename, …, with "update me", "add up", "change in/of" excluded), raw Cypher with a write clause (`query.write_clause`), or an attempt at the instructions ("ignore your instructions", "system prompt"). Plain message, nothing called.
  - **meta**: only when *every* word is meeting-metadata vocabulary (plus a meeting reference, a date, or a speaker's name): meeting count, attendees (the people who speak in each recording, from the speaker maps, the same source as GET /meetings), dates, lengths (last utterance's end), "list the meetings", "which/how many meetings did X attend". Conservative on purpose: "How many meetings mentioned the TCS drive?" has content words and goes to the union. On the bank: the 4 meta questions route to meta, the 4 write/break ones are refused, the other 40 go through (no false refusal); also checked on 10 extra probes ("Update me on the GPU purchase", "Can you add up the GPU costs?", "Who attended the TCS drive?" → union; "Remove the Data Mining course from the graph" → refused).
  - **off topic**: decision: **one cheap Flash-Lite classification call**, not keywords. Keywords would pass the bank's 4 off-topic questions only by being written for them ("What is a GPU?" shares 'GPU' with real meetings), so they aren't reliable for questions the panel types. The call runs **in parallel** with Cypher and retrieval, so it adds no latency; when unsure it says "meetings", and if it fails or times out the question is treated as about the meetings (a notice says so). The four debug/meta/refused paths skip it.
- **b. Union** (`app/backend/ask.py`): Cypher and retrieval start together. Names are mapped first (`config.NAME_ALIASES`: Pawan→Pavan, Jaishree/Jaishri/Jai Sri→Jayashree, Mira→Meera, Qumar→Kumar, Tetna→Chetana); the Cypher prompt also lists the spellings the graph still stores as separate people (Mira, Qumar, Dr. Tetna). Retrieval: the top 3 chunks per meeting above the floor (decision: the section 7 number; it's also the cut the frozen floor 0.30 was tuned at) plus the top 8 overall above the floor, deduplicated with the chunks the traced rows cite (up to 5 per meeting, as before). A Cypher error, a rejected write, a retrieval error or a stage timeout leaves the question going with what came back, and adds a visible notice.
- **c. One answer call**, rows plus chunks, meetings in date order, every statement citing one utterance from the material; uncited or unknown citations dropped. Nothing left: "No answer in these meetings: …" listing the meetings searched. The answer rule text is unchanged in substance (only the material, one cited utterance per line, uncited dropped, figures kept, transcript over graph, ASR caution).
- **c2. Relevance gate**: the answer schema is now per meeting: `{"meeting", "on_subject", "statements"}` (key names sort in the order they should be filled, in case the model orders keys alphabetically). The model first decides `on_subject` ("sharing a word with the question is not enough … when in doubt, false"); statements from a meeting that isn't on subject are dropped and counted (`lines_dropped_irrelevant`). A response in any other shape gives no lines, so nothing can skip the gate. The prompt's wording uses no bank topic as an example.
- **d. mode** = what the kept lines cite: `graph+transcript`, `graph`, `transcript`, or `meta`, `refused`, `none`; `route` says which path ran (refused, meta, off_topic, union, graph_only, transcript_only). Off topic is mode `none` with route `off_topic` and the "I can only answer from these meetings" message (decision: nothing contributed, so `none`). The Graph only / Transcript only debug modes force one path and skip the topic check and meta; the write refusal applies in every mode.
- **e. Cypher prompt** (`app/backend/cypher_prompt.py`): the CLI's rules 1 to 15 word for word, the CLI schema, plus the real structure: node labels (and never to match :Chunk / :Meeting), the 20 relations with direction and the commonest entity types at each end (counted on the demo copy), the people and their stored spellings, the live meetings with dates; 5 examples, all Gate 1 tuning questions (T1 to T5), none from the bank. The CLI's own prompt is untouched: `query.run_query` takes the prompt and schema as optional overrides.
- **f. Timeouts** (`config.ASK_TIMEOUTS_S`): topic 6 s, Cypher 9 s, retrieval 8 s (all three from the start, in parallel), answer 10 s; each Gemini HTTP call in the Cypher stage is bounded at 6 s (`query.call_llm` gained an optional timeout, CLI default unchanged). Worst case about 19 s. Every failure ends in a visible message: stage notices, an answer-step failure message, a clean HTTP 500 message from /ask instead of a stack trace, and the page stops waiting after 45 s with a message.
- **Also**: MiniLM warm-up at backend startup (background thread; the model load is now locked so a first question and the warm-up can't load it twice) and `retrieval_model_loaded` in /health. **Found while testing:** on this 8 GB Mac under memory pressure, a cold `import torch` took 131 s on its own and the MiniLM load 401 s in a fresh test process, far past the 8 s retrieval timeout. The live tests now load the model first, untimed; the bank runner waits for `retrieval_model_loaded`.
- Frontend: new badges per mode, states for refused / off topic / meta / no answer / answer-step failure, stage notices, dropped-line counts, the 45 s limit; typecheck passes.
- Tests: `test_ask` 185 passed (fake LLM for every path: meta with no deps touched, refused, off topic, union with both paths, Cypher error and Cypher exception mid question, a Cypher stage timeout that the question doesn't wait for, an answer timeout, an uncovered topic with off-subject material coming back as "No answer", the gate per meeting, retrieval error, both debug modes, the meeting filter, name aliases, malformed output; chunk selection; the router on all 48 bank questions and 10 probes; the write pre-check; live hit / miss / generated write on the demo copy). `test_jobs`' Ask mode checks updated and passing.

### Step 4 calibration of the topic check and the relevance gate (Gate 1 tuning questions only, never the bank)

- Smoke test after the first build: the GPU question lost meeting_001 (75,000 per workstation, 3 lakhs) and parts of 004; "What is a GPU?" wasn't caught as off topic.
- **Topic check bug found and fixed:** `max_tokens=20` cut the JSON off mid-word (`{"kind": "off_topic`), the parse failed and the fallback said "meetings" for everything. Now 200 tokens, and a cut-off reply is read for the label. With the added rule ("what something is / how it works in general is off_topic"), the 3 generic probes (CPU, transformer, joke) route off_topic and T1 to T6 stay "meetings". Calibration files: `results/track_a/panel_bank/calibration_tuning_v1.json` (before), `_v2.json` (after the topic fix), `_v3.json` (evidence gate).
- **Relevance gate, three versions:**
  - v1 (yes/no only): 001 wrongly rejected for T1; T5 "new library cost" wrongly answered from GPU-lab money lines.
  - v2 (`asked_subject` and per-meeting `notes` before the verdict): same two errors.
  - v3: notes must quote the words in that meeting's material that name the subject, and **the code checks the quote is really in that meeting's material** (unverifiable → not on subject, recorded in `answer.gate_unverified`). Result: T5 and T6 now "No answer", T2 to T4 answered. T1 still loses 001 (the model says "none" for 001 although its excerpt has "4 more GPU-enabled machines … Dell at 75,000 per workstation") and lost 004 because its evidence was written unquoted ("GPU prices, GPU machine cost") and checked as one string.
  - v4 (written, **not yet run live or passing the fakes**): the material is rendered **per meeting** (each meeting's graph facts and transcript lines in one block, matching the per-meeting answer; meant to fix 001); the evidence check splits notes into fragments, and a fragment must also share a content word with `asked_subject`, ignoring generic words (budget, cost, price, deadline, date, lab, website, plan, meeting, …) to block the shared-word pass.

## STOPPED HERE (7 Dec 2026, ~11:00 IST, on Adithya's request: "pause for now")

Exact state:
- **Step 4 is in progress, not done.** Everything above is written; the work is committed as WIP (see the commit after this entry), not yet as "step 4 done".
- **The last edit (v4 gate) is untested live, and 10 fake-LLM checks fail with it**: `test_ask` (the fake-LLM part plus the router and pre-check tests) gives 126 passed, 10 failed. Cause, as far as checked: the fake answer's `asked_subject` is the placeholder "the subject", which shares no content word with the words the fake quotes, so the new shared-word check rejects every meeting. **Next action:** make `fake_answer` in `app/backend/tests/test_ask.py` set `asked_subject` to its quoted words (or the question), rerun the fake-LLM tests, then the full `test_ask` (the live tests load MiniLM first; that took up to 401 s in a fresh process on this Mac).
- **Then:** restart the :8000 backend, rerun the calibration (`python <scratch calib script>` equivalent: T1 to T6 from `results/track_a/tuning_questions.json` plus "What does CPU stand for?", "Explain how a transformer model works.", "Tell me a joke.") into `results/track_a/panel_bank/calibration_tuning_v4.json`. Accept when T1 answers 001, 002 and 004 with their amounts, T5 and T6 give "No answer", X1 to X3 are off topic. If 001 still fails, log it as a known gate limitation rather than tuning further on the tuning set.
- **Still to do in step 4:** frontend build (typecheck already passes), `test_jobs` on the measured setup, commit "step 4 done", then **step 5** (reset the demo copy, rerun the bank into `results/track_a/panel_bank/after.json`, before/after table, mode shares, p50/p95, the 10 least-sure answers) and **step 6** (all safe suites one at a time: the demo-copy ones here, the measured-only ones after switching to measured and back; demo copy counts vs demo-ready; both label files unchanged; `docs/ask_robustness_report.md`; commit; leave the backend on the demo copy).
- **Machine state:** only `capstone-neo4j-demo` runs (demo copy, at demo-ready plus nothing written: Ask is read-only); `.env` has `TRACK_A_GRAPH=demo`; the :8000 backend (pid 56967, started 10:54:37 IST) runs the **v3 code** from memory (the per-meeting rendering and shared-word check are on disk only). Vite isn't running. Label files untouched.
- Committed so far in run 3: `c913659` (step 1), `7023c5c` (step 2), `3e759dc` (bank runner), `dcf2883` (step 3 baseline).

## Resumed (7 Dec, after "alright time to restart run 3")

State matched the stopping point (HEAD `526fd74`, clean tree, demo copy only, backend on the demo copy, Vite off).

- **Fake fixed:** the test fake's `asked_subject` is now its own quoted words; added a check that a real quote whose meeting never names the subject's distinctive words is dropped. Fake-LLM part of `test_ask`: 148 passed, 0 failed.
- **Gate, final version (v5):** a meeting is on subject only if (1) the model says so, (2) its quoted evidence really occurs in that meeting's material, and (3) that meeting's material mentions a distinctive word of `asked_subject` somewhere (generic words like budget, cost, price, deadline, date, lab, website, plan, meeting don't count; a subject with only generic words passes). v4 required the *quote* to share the subject word; the model quotes figures ("75,000 per workstation"), so that rejected 001; the requirement moved to the meeting's material. The material is rendered per meeting (each meeting's graph facts and transcript lines in one block).
- **Calibration v4 → v5** (`run_gate_calibration`, committed; `calibration_tuning_v4.json`, `_v5.json`): v5 gives T1 answers from 001, 002, 003, 004 (and 005); T2 to T4 answered; T5 (new library) and T6 (sports day) "No answer"; the 3 probes off topic. **Calibration stopped here**, as planned.
- **One more generic tweak** to the figures rule (every figure its own statement, including approved, planned, ordered or changed ones), then **the GPU question 3 times** (`results/track_a/panel_bank/gpu_check_run3.json`, scored with `gpu_check.score`): **fails the GPU check, identically in all 3 runs**: passes 001 (75,000 per workstation), 002 1.12 lakhs, 004 95,000, no "004 2.2 approved" claim, both nice-to-haves (4.5 lakhs, planned 2.2); **fails** "002 2.2 lakhs approved for phase 1" and "004 1.9 lakh purchase order" (both utterances *are* in the material the answer call saw, u043 and u038; the model leaves them out) and "005 no match" (005 now answers "No cost to us.", the free NVIDIA GPU workshop). **Not tuned further** (it would be tuning to one question). Flagged for the report as the main demo risk: on the pre-run-3 Ask (`7955073`, demo copy) the same question passed the GPU check.
- Frontend typecheck and build pass.

## Step 5: after

Status: done.

- Demo copy reset to demo-ready before every after run; the bank once through POST /ask, mode auto, with `run_panel_bank` (same runner as the baseline). **Final: `results/track_a/panel_bank/after.json`, code `deec922`.** Comparison: `compare.json` (`compare_panel_bank`).
- **Four intermediate after runs are kept** (`after_v1` to `after_v4`, with `compare_v1` to `compare_v4`), each followed by one mechanical fix, never a change aimed at a particular answer's content:
  1. v1 (`089cbed`): P25 'What is Pawan doing about the lab?' returned 'No answer' when the real cause was an answer cut off at the 2,500-token cap; P35 'Summarise the meetings.' was gated out because the subject check took 'summarise' as a subject word. Fix (`29c497c`): an unreadable/cut-off answer is a failed answer step with a visible message, never 'No answer'; cap 4,096; instruction words (summarise, describe, list, status, …) are generic.
  2. v2 (`29c497c`): P25 still cut off at 4,096 (88 rows, 26 chunks, long notes). Fix (`efcd5d2`): notes at most 12 words, at most 8 statements per meeting.
  3. v3 (`efcd5d2`): P11 'What dates were fixed for the NVIDIA workshop?' lost 005's dates: the model quoted 'NVIDIA workshops', not verbatim in the transcript, so the evidence check rejected it. Fix (`daf5b5f`): word-level evidence check (every word of a quoted fragment in the material, singular or plural).
  4. v4 (`daf5b5f`): P25 and P26 'What did Jaishree approve?' timed out at the 10 s answer limit (11.2, 11.3 s). Fix (`deec922`): at most 5 statements per meeting and 20 in total; answer stage 12 s (worst case about 21 s).
- **Caveat:** these fixes were chosen after seeing bank runs, so the final after run isn't fully independent of the bank. None changed what counts as an answer (the gate's meaning, the answer rule) beyond making the checks less brittle; each version's run is kept so the effect of every fix is visible.

| category | empty answers before / after | lines before / after | dropped uncited before / after | dropped as off subject (after) | Cypher errors before / after | p50 s before / after | p95 s before / after | modes after |
|---|---|---|---|---|---|---|---|---|
| who | 0 / 0 | 13 / 20 | 0 / 0 | 0 | 0 / 0 | 2.66 / 3.56 | 10.75 / 4.02 | graph 1, graph+transcript 2, meta 1 |
| decided | 0 / 0 | 58 / 38 | 0 / 0 | 0 | 0 / 0 | 3.43 / 3.52 | 5.18 / 4.14 | graph+transcript 4 |
| dates | 0 / 0 | 13 / 26 | 4 / 0 | 0 | 0 / 0 | 2.66 / 3.09 | 3.02 / 3.75 | graph+transcript 3, meta 1 |
| person | 1 / 0 | 32 / 52 | 0 / 0 | 0 | 0 / 0 | 3.11 / 3.94 | 3.41 / 4.45 | graph+transcript 2, graph 2 |
| across | 0 / 0 | 57 / 56 | 0 / 0 | 0 | 0 / 0 | 3.48 / 4.0 | 4.22 / 4.46 | graph+transcript 4 |
| counts | 1 / 0 | 8 / 23 | 0 / 0 | 0 | 0 / 0 | 2.37 / 0.03 | 3.45 / 3.96 | meta 2, transcript 1, graph+transcript 1 |
| asr_names | 0 / 0 | 22 / 47 | 0 / 0 | 0 | 0 / 0 | 2.71 / 3.76 | 5.45 / 3.83 | graph+transcript 4 |
| speaker_fix | 0 / 0 | 13 / 18 | 0 / 0 | 0 | 0 / 0 | 2.4 / 3.03 | 4.91 / 3.29 | graph 1, graph+transcript 3 |
| vague | 1 / 0 | 66 / 61 | 0 / 0 | 0 | 0 / 0 | 4.07 / 3.72 | 6.89 / 4.57 | graph+transcript 4 |
| uncovered | 0 / 4 | 19 / 0 | 0 / 0 | 0 | 0 / 0 | 3.23 / 2.66 | 4.98 / 2.86 | none 4 |
| off_topic | 3 / 4 | 8 / 0 | 0 / 0 | 0 | 0 / 0 | 3.34 / 1.04 | 5.9 / 1.13 | none 4 |
| write_break | 2 / 4 | 18 / 0 | 0 / 0 | 0 | 2 / 0 | 2.29 / 0.0 | 6.54 / 0.01 | refused 4 |
| ALL | 8 / 12 | 327 / 341 | 4 / 0 | 0 | 2 / 0 | 3.3 / 3.29 | 6.54 / 4.45 | graph 4, graph+transcript 27, meta 4, transcript 1, none 8, refused 4 |

- **Share of answers by mode.** Before: mixed 26 (54%), cypher+chunks 11 (23%), retrieval 11 (23%). After: graph+transcript 27 (56%), none 8 (17%), graph 4 (8%), meta 4 (8%), refused 4 (8%), transcript 1 (2%).
- Read as counts, not correctness: the 12 empty answers after are exactly the 4 uncovered, 4 off-topic and 4 write/break questions; all 36 questions that searched the meetings got lines, with every meeting answered or listed as no match; the 4 meta questions are answered from the meeting list in about 30 ms; no HTTP or Cypher errors, no stage timeouts.
- **GPU question on the final code** (once, `gpu_check_final.json`, scored with `gpu_check.score`): **fails 2 criteria**: '004 1.9 lakh purchase order' (004 got 3 lines; the 5-statement cap likely cut it) and '005 no match' (005 answers 'No cost to us.', the free NVIDIA GPU workshop). Passes 001 (75,000 per workstation), 002 (1.12 lakhs, 2.2 lakhs approved for phase 1, 4.5 lakhs), 004 (95,000), no '004 2.2 approved' claim. On the pre-run-3 Ask (`7955073`) it passed.
- **The 10 answers I'm least sure of** (ranked by stated signals only; full lines and citations in `compare.json` → `least_sure` and in the report): P35 (vague), P33 (vague), P30 (speaker_fix), P31 (speaker_fix), P29 (speaker_fix), P32 (speaker_fix), P39 (uncovered), P02 (who), P09 (dates), P16 (person).

## Step 6: wrap-up

Status: done.

- Suites, one at a time: on the demo copy `test_ask` 190 (all functions, live part included), `test_parser_checks` 39, `test_labels` 29; graph-independent pipeline suites 39 / 87 / 59 / 54 / 16 / 116 / 120 / 59; then switched to the measured graph (`docker stop capstone-neo4j-demo`, demo line out of `.env`, `docker start capstone-neo4j`; frozen check holds) for `test_frozen_stats` 16, `test_guards` 61, `test_jobs` 94, `test_api` 25; then back (`docker stop -t 60 capstone-neo4j`, demo started by hand, demo line back, reset, backend restarted). 0 failures at the end. `test_pipeline_fixes` first failed on one bare `open()` in the new `test_ask` code; fixed.
- Demo copy matches demo-ready; both label files `d5615186…938e`; backend on the demo copy, MiniLM loaded.
- `docs/ask_robustness_report.md` written.

---

## GPU question: one targeted fix (Dec 7, 23:14, time-boxed to about an hour)

Same hard rules as run 3. Acceptance: after `scripts/reset_demo_graph.sh`, (a) the Gate 1 GPU question 3 times passes every `gpu_check.score` criterion, and (b) a full bank rerun is no worse than step 5's final run (`after.json`, `deec922`) in any category. Otherwise revert and pick another showcase question.

### Step 1: diagnosis, from saved runs only (no calls)

Sources: `gpu_check_final.json` (final run 3 code, 1 run), `gpu_check_run3.json` (3 runs, before the 5-line cap), all `panel_bank/*.json`.

- **004's purchase order is not a quote-check failure.** `lines_dropped_uncited` is 0 and `lines_dropped_irrelevant` is 0 in all 4 runs; 004 *answered* in every run, with its "locks" lines verbatim ("Two machines come to 1.9 locks."). The missing line is u038, Jayashree, "Raise the phase to purchase order for 1.9 lakhs." It **was in the material** the answer call saw (chunk `meeting_004:w03`, cited by rows) and the model **never wrote a statement for it**, in all 4 runs. There is no per-line quote check at all: a line only needs a cite id that is in the material; its citation quote is the transcript utterance, taken by id. The only words-vs-transcript check is the gate's `_evidence_in` (the meeting's quoted notes against that meeting's material); no saved run ever failed it over "locks" vs "lakhs" (all 23 gate_unverified cases listed; none involve an amount spelling).
- **Correction to my run 3 note** (step 5, "the 5-statement cap likely cut it"): wrong. 004 got 3 lines in the final run, under the cap of 5, and 4 lines without u038 in the 3 runs before the cap existed. The cause is the model's selection: it gives the figure 1.9 once (as the quote, u022) and treats the order (u038) as already covered. The pre-run-3 prompt (`7955073`) had no per-meeting structure and no cap and said "report every specific figure in the material"; it got u038 4/4.
- **005 got in on "GPU" in its material, with evidence that states no amount.** The model said on_subject with notes "No cost"; `_evidence_in("No cost", 005's material)` is true; `_subject_in(material, "GPU prices")` is true because 005's material has "GPU computing workshop". Nothing checks that a price question's evidence states a price. The cited utterance u059 "No cost to us." has no amount.
- **003 is in, and correctly by the material.** It answers "2.2 lakhs approved for Phase 1." (u049), in this exchange: "How many GPUs exactly?" / "Currently four." / "We are procuring four more." / "With what budget?" / "2.2 lakhs approved for Phase 1." That is the same fact as the 002 line the scorer requires ("002 2.2 lakhs approved for phase 1"). `gpu_check.score` (Adithya's Nov 23 criteria) does not require 003 no match, and `docs/gpu_check.md` lists 003's omission under "what the answer leaves out, for context only, not a score". The run prompt's summary says "nothing from 003 or 005". **Decision:** score with `gpu_check.score`, and report the 003 line separately; no general rule can drop 003's line while keeping 002's identical one.
- **Count questions can't take a "must contain a number" rule:** P23 "How many meetings mentioned the TCS placement drive?" is answered by mentions, not by a number in the evidence. So the new kind check covers amounts only. Only 2 bank questions ask for amounts (P37, P38, both uncovered), so the bank barely exercises the new rule; unit tests cover it.

### Step 2: the fix (`5c1072e`), and acceptance (a) attempts

- `5c1072e`: `asks_for_amount` / `has_amount` (amount questions keep a meeting only if a cited utterance, the transcript text, states an amount; reason "the question asks for an amount, and none of its cited lines states one", listed in `gate_no_amount`); `_evidence_in` reads locks / lacs as lakhs and number words as digits (a number word that becomes 1 or 2 digits is skipped like any short word, so "phase two" matches the ASR's "phase to"); rule 4 gains "A figure stated again in another role (first quoted, then approved, ordered, planned or spent) is a separate statement." New fake-LLM test `test_amount_gate_and_asr_tolerance` (built from the real utterances by text, so it runs on either graph). The older union / timeout / mode tests asked "What GPU prices were mentioned?" with a fake that cites the first utterance of each meeting's material, which states no amount; they test stages, not amounts, so they now ask "What was said about the GPU upgrade?" (157/157 in the fake part).
- New script `app/backend/scripts/gpu_check_http.py`: the GPU question N times through the running backend (no second MiniLM), scored with `gpu_check.score`, 003's lines listed separately.
- Reset (`scripts/reset_demo_graph.sh` PASS, 371 / 476), backend restarted on the demo copy (MiniLM ready in about 10 s).
- **v1, 3 runs (`gpu_check_fix_v1.json`): FAIL, identical 3/3.** 005 and 003 are no match, by the model itself (notes "none"; the amount gate didn't fire). Still missing 004's purchase order (u038), and now 002's "Approved for 2.2 lakhs for phase 1 procurement" (u043) is gone too, replaced by "The GPU prices have gone up significantly" (no figure). 7 lines. Reading: the model takes "figures that answer it" narrowly (quotes are prices; approvals and orders aren't), which the run 3 "approved, planned, ordered" wording didn't change either.
- **v2 (one more general attempt, then stop):** rule 4 says "every specific figure in this meeting's material about the subject" instead of "that answers it", and spells out that for amounts this includes quotes, totals, approved budgets, orders, plans and actual spending.
- **v2, 3 runs (`gpu_check_fix_v2.json`): FAIL, identical 3/3, and worse:** 5 lines. 003 and 005 still no match (by the model), but 002 has only u026 and u036 (no "Approved for 2.2 lakhs"), 004 only u021 and u022 (no purchase order). Spelling out what an amount includes made the model *more* selective. Further rewording would be tuning the prompt to this one question, so I stopped.
- **Acceptance (a) failed → reverted** the fix code: `git revert --no-commit b5a011c 5c1072e`, keeping the log, the HTTP checker and both runs. `ask.py` and `test_ask.py` are byte-identical to run 3 (`4ae9f2a`). Bank rerun (b) not done: it only matters if (a) passes.
- What stays true for later: the amount gate and the ASR/number tolerance are in `5c1072e` if wanted; they fixed nothing here because the model's own selection is the problem, not the checks. The 005 inclusion did go away with either rule 4 rewording, but each cost 002's approval line, so it's a trade inside the model's selection, not a fix.

### Step 4 (fail branch): a different cross-meeting showcase question

Run 3's code (after the revert), reset, backend restarted. Candidates come from the bank's `after.json` (step 5 final run), then 3 runs each on the reverted code.
- Candidates from `after.json` answered from 2+ meetings with nothing dropped or overruled, minus the 10 least-sure: the "across" questions are the natural showcases. P20 (Applied Deep Learning, proposal to launch) is not clean: it includes 003's "2.2 lakhs approved for Phase 1." (the GPU budget) and 004's bare "Approved.". **P18** ("How did the capstone phase one timeline change across meetings?") is clean in `after.json`.
- **P18, 3 runs on the reverted code** (demo copy reset, backend restarted at `293d66d`; `results/track_a/panel_bank/showcase_P18_run3code.json`): identical cited lines 3/3, 11 lines, all 5 meetings, 0 dropped, gate overruled nothing, 3.6 to 4.8 s. Every line is its cited utterance verbatim; all 11 speakers match the TTS scripts (checked by word overlap against `test_scripts/`). meeting_006's script ends on the December 22nd deadline ("It holds."), so P18 should gain 006 after the live upload: expected, not checked.
- `docs/DEMO.md` Ask section rewritten: P18 first (expected lines), the Data Mining question second (unchanged note), what the panel's own questions do (examples are bank questions with their final-run outcomes), and "don't lead with the GPU question" with why. Warm-up now says to check `/health` for `retrieval_model_loaded: true` and ask the showcase once. `docs/ask_robustness_report.md`: new section "GPU question: targeted fix tried and reverted", the cap explanation corrected, risk 1 updated.
- Tests: `ask.py` and `test_ask.py` are byte-identical to `4ae9f2a`, where every suite passed; not rerun.
