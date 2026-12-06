# Track A: final UI, demo graph and live questions

Version 2, written 6 Dec 2026. Replaces version 1 of this file. Final review: **Wed 9 Dec**. Code freeze: **end of Mon 7 Dec**.

**Setup:** copy this file into the repo as `docs/TRACK_A_UI_FINAL.md`, replacing any older copy, so Claude Code can read it. Every prompt below points at it.

- **Design:** the "Meeting KG: final UI" canvas (https://claude.ai/artifact/6jXveGL5S7RfM1gyAsmhPt), six screens. Claude Code can't open it, so section 3 describes each screen in words. If you want it to compare its screens against the design, save screenshots of the six artboards into `docs/wireframes_final/`.
- **Spec still applies:** `TRACK_A_UI_SPEC.md` and `docs/wireframes/README.md`. Where they disagree with this file, this file wins.

## 1. Order of work

| Run | What | When | Makes LLM calls? |
|---|---|---|---|
| 0 | Held out QA baseline | Now, before anything changes | Yes, /ask only |
| 1 | Build the UI on `ui-complete` | Right after run 0 | No |
| 2 | Demo copy of the graph, reprocess 003 and 005, prepare meeting_006 | After run 1's report looks good | Yes, extraction for 003 and 005 |
| 3 | Make Ask robust to the panel's own questions | After run 2 | Yes, /ask only |
| 4 | Freeze: merge, smoke test, demo notes | Mon 7 Dec evening | One smoke test pass |

Runs 1 to 3 are unattended: Claude Code posts a short report after each phase and carries on. It stops at three points: Phase 0 of run 1 (permissions), the speaker mappings in run 2, and the end of each run.

**Fallback:** if runs 1 to 3 aren't all passing by Monday evening, skip run 4's merge and demo from the tag `demo-safe-dec6`.

## 2. Decisions, explained

1. **A separate branch, with the current demo tagged.** The build happens on `ui-complete`, and `demo-safe-dec6` marks the version that works today. If the new build isn't ready by the freeze, nothing is lost: you demo the tag.
2. **A separate demo copy of the graph.** The measured graph (362 entities, 469 relations, the 30 labelled triples, 47% precision) is what the deck, the report and the paper cite. Re-extracting 003 and 005 into it would change the graph under those numbers. A second Neo4j container restored from a dump keeps the measured graph untouched, and the header badge says which one is live, so nothing on screen contradicts the slides. Only one container runs at a time, because of the 8 GB Mac.
3. **Reprocess 003 and 005; don't write new ones.** Claude Code found diarization was correct: only the speaker names were wrong. Reusing the same transcripts with the correct names gives a clean before and after, costs no diarization time, and keeps the meetings' content the same.
4. **A Confirm speakers step in the upload flow.** The name swap happened because the model named a speaker after someone he addressed and the elimination step guessed the rest. A person confirming the mapping fixes the cause, not just these two meetings. It also adds no LLM judgement, and it's a visible feature to demo.
5. **The speaker mappings for 003 and 005 come from the scripts.** The meetings are synthetic, so the scripts say who said each line. Claude Code matches voices to script lines mechanically and you confirm. No LLM decides who someone is.
6. **The live upload uses a diarized transcript, not audio.** Diarization runs at 2 to 3 times the audio length on this Mac, so even a 2 minute meeting would take 4 to 6 minutes on stage. The transcript path skips diarization and finishes in about a minute. Audio uploads stay in the product; they're just not run live.
7. **The second model is Gemini Flash, not local Llama.** Llama 3.1 8B needs about 5 GB, and the Mac is already borderline with Neo4j running. Flash is an API call, it's the same model as Track B's second teacher, and it gives you a line for the panel: "the stronger teacher cut errors from 40% to 16%". Llama is listed only if it's installed, marked slow.
8. **The QA baseline runs before Ask changes.** The held out QA must measure a fixed configuration. Running it first locks in an honest number; Ask can then be improved for the demo, and the report says which version the QA measured. Running it doesn't need the expected answers, so the authorship question doesn't block it.
9. **Cypher is read only.** With panel members typing their own questions, a question like "delete all meetings" must never produce a write query. Read transactions plus a check for write clauses close that hole.
10. **Ask runs graph and transcript search together ("union, not fallback").** Today Ask tries Cypher first and only falls back if Cypher fails. A query that runs but returns the wrong rows never triggers the fallback, which is exactly what unpredictable questions cause. Running both every time and citing every line means structured questions get the graph's precision, other questions still get answered from the transcripts, and nothing uncited survives. The mode badge shows what contributed, which is also your evidence that the graph does work.
11. **Meta and off-topic questions skip the LLM.** "How many meetings are there" is answered from the stats endpoints, so it can't be wrong. "What is a GPU" gets "I can only answer from these meetings".
12. **The transcripts don't go whole into the prompt.** With 6 meetings that would work, but it invites "so why build a graph?". Keep it as your answer instead: it doesn't scale, can't count or track deadlines reliably, and loses the entity merging.
13. **A separate question bank for testing.** Tuning Ask on the held out QA questions would make that number meaningless. Run 3 writes its own 40 question bank and never opens the QA file.
14. **A demo-ready dump and a smoke test.** The live upload adds meeting_006, so the demo copy has to be reset before every rehearsal and before going in. The dump makes that one command. The smoke test checks the whole demo path in about a minute on Wednesday morning.
15. **meeting_006 is written by Claude (appendix A).** The meetings are synthetic anyway; say so. It continues the GPU, API credits and MoU storylines from 004 and 005, has every speaker addressed by name, uses only the four people who already have voices, and adds a fourth GPU line so the cross-meeting answer visibly grows when it's uploaded.

## 3. Screens

All screens share one header: the KG logo, nav (Meetings, Graph, Ask), a badge naming the live graph ("Graph: measured" or "Graph: demo copy", from the backend's config), and the Neo4j health indicator from `GET /health`. Look as in the wireframes README: IBM Plex Sans and Mono, ground `#F4F4F2`, white cards with a `#C9C9C4` border and 10 px radius, accent `#2F5BD3`, highlight `#E8EEFC`. Warnings: background `#FFF4E0`, text `#6B3E00`. Errors: background `#FDECEA`, text `#8A1C12`.

1. **Meetings (`/`)**
   - Left column, "Add a meeting": a two-way switch (Audio / Diarized transcript) that changes the drop zone's text; meeting name; meeting date; attendee list as removable chips plus a text input; extraction model; a "Replace the existing meeting with this name" checkbox; Process button.
   - Live tracker card, polling `GET /jobs/{id}` every 2 s: stages Diarize (shown as skipped for a transcript), Parse, **Confirm speakers** (paused, with a "Review now" link), Extract (window i of n), Resolve, Write; elapsed time; a warning slot for `ParseError` and the speaker warnings.
   - Right column: search box, four stat cards (meetings, entities, relations, `discussed` share) for the live graph, one line under them quoting the measured graph ("362 entities, 469 relations, precision 47% on 30 sampled triples"), and the meetings table (meeting, date, length, speakers, entities / relations, model, status chip: In graph, Reprocessed, Waiting for you, Processing, Failed).
2. **Confirm speakers (`/jobs/:id/speakers`, new)**
   - One card per diarized voice: label, turn count, two sample lines with timestamps, a warning if one applies, an attendee dropdown (plus "Not an attendee") preset to the proposed name, and where the proposal came from (the model, elimination).
   - Warnings: "named after someone they address" and "named by elimination".
   - Each attendee maps to one voice at most. Buttons: Cancel job, Confirm and extract.
3. **Meeting view (`/meetings/:id`)**
   - Title, date, length, speakers, model; "Open in graph" and "Ask about this meeting".
   - Audio player with play button and scrubber (extra).
   - Transcript as chunk cards; clicking a chunk highlights it and filters the triples to that chunk.
   - Triples: subject, relation (mono), object, an "In sample" chip for the 30 sampled triples, the citation, Correct / Wrong / Unsure buttons and the error type dropdown. Annotator name field.
   - A banner while the demo labels file is active: "Demo mode: clicks go to the demo labels file. The 30 measured labels are locked."
4. **Graph (`/graph`)**
   - Filters: meeting checkboxes, entity type dropdown, a "Hide `discussed`" switch (on by default, showing how many edges it hides), "Show source transcript chunks".
   - Cytoscape graph.
   - Node panel: name, type, merged aliases, the meetings that mention it (links), its edges, "Ask about <name>".
5. **Ask (`/ask`)**
   - Question box, meeting filter, Mode (debug) dropdown defaulting to Auto, Ask button.
   - The mode badge from the response.
   - One card per meeting with its answer lines and citation chips (speaker and timestamp, linking to the meeting).
   - A "No match in …" line listing the meetings the backend returned as no match.
   - A collapsible "Generated Cypher".
   - "Was this answer useful? Yes / No", logged to its own file, never mixed with the QA score.
   - Side panel: retrieved chunks with meeting, speaker, time and similarity; recent questions (extra).
6. **States (any screen)**
   - **Job failed at parse:** the stage marked failed, the `ParseError` message, "Nothing was written to the graph."
   - **Backend down:** a banner naming `localhost:8000`, auto retry and a Retry button; the page keeps what it last loaded.
   - **Neo4j down:** the indicator shows unreachable, plus a banner.
   - **Empty graph,** and **the 500 node cap notice.**
   - **Ask with nothing found:** "No answer in these meetings… Nothing is made up."

## 4. Run 0: held out QA baseline

```
Held out QA baseline. Touch no label files and change no code.
1. Confirm the backend is connected to the main (measured) graph with the frozen config. Record the commit hash and the config values (similarity floor, extraction and answer models).
2. Run every question in heldout_questions.json through POST /ask once, with the current default behaviour. Save question, mode, Cypher, rows, answer lines, citations, latency and any error to results/track_a/qa_heldout_baseline.json. Do not score, summarise or judge the answers.
3. Commit it with a message naming the commit and config it ran on. Don't push.
```

## 5. Run 1: build the UI

```
Autonomous run 1: finish the Track A UI on a separate branch. Read docs/TRACK_A_UI_FINAL.md first; where it disagrees with TRACK_A_UI_SPEC.md or docs/wireframes/README.md, it wins. I won't be watching after Phase 0. Don't ask questions; take the safer option, log decisions in docs/ui_build_log.md and keep going. If something is blocked, log it, skip it and move on.

HARD RULES
- Never label data, never post labels, don't touch any label file. The .env demo labels line stays.
- Don't re-extract or modify the 5 frozen meetings. Don't change the extraction prompt, the taxonomy or the model defaults.
- No real LLM or Gemini calls and no diarization runs in this run. Tests use a fake LLM and a fake diarizer.
- Don't ingest any meeting into Neo4j or output/. That's run 2.
- Don't open heldout_questions.json.
- No force push, reset, rebase, branch deletion or file deletion. Undo with git revert. Don't push anything.
- Neo4j: stop it only with `docker stop -t 60 capstone-neo4j`, and only if the dump requires it; restart it straight after.
- 8 GB Mac: one heavy job at a time.
- After every phase, post a short report in the chat (status, commits, findings, anything blocked), append it to docs/ui_build_log.md, then carry straight on without waiting.

PHASE 0 (I'm here)
List every command you'll need so I can allow them once. Wait for go.

PHASE 1: safety net
1. Fast-forward track-a-ui to demo-fixes locally. Tag that commit demo-safe-dec6.
2. Take a Neo4j dump of the current graph, kept outside the repo, following Neo4j's documented procedure. After any restart, confirm 362 entities and 469 relations. Log the dump's path.
3. Create branch ui-complete from the tag. All further work goes there.

PHASE 2: guard the frozen numbers
1. Scope the frozen stats check to the 5 frozen meetings, as in plan item 3 of docs/track_a_finish_plan.md: the 8 relation queries, the 5 entity queries and report_graph.py. Confirm it still gives 362 and 469.
2. New and reprocessed meetings never write to output/coverage.json, output/adherence_constrained.json or anything else the frozen numbers come from. Give them their own output path.
3. pipeline.py fails loudly, with a non-zero exit and a clear error, when it can't reach Neo4j. No silent flat-file fallback.
4. A script character with no voice entry raises an error instead of falling back to Priya's voice.
5. Speaker warnings: flag a name assigned by elimination, and a speaker named after someone they address in their own lines. Warnings only; the mapping logic stays.
6. A config value names the live graph ("measured" or "demo copy"). "Replace the existing meeting" is refused for the 5 frozen meeting ids whenever the live graph is "measured".
Tests for each. All existing suites must still pass.

PHASE 3: backend
1. Install python-multipart in the backend venv. Build the run_meeting wrapper from Gate 1 so the backend calls the same code as the CLI, plus the extraction progress hook.
2. POST /meetings takes audio or a diarized transcript, a model choice, a meeting name, a date, an attendee list and a replace flag; it returns a job id. One job at a time in a background worker. Store the date and the model on the meeting.
3. Stages: diarize (skipped for a transcript), parse, confirm_speakers, extract, resolve, write. Each reports status, a counter where one exists, elapsed time and warnings. GET /jobs/{id} for polling.
4. After parse, the job pauses at confirm_speakers with, per voice: label, turn count, two sample lines with timestamps, the proposed name, its source (model or elimination) and any warning. Proposed names come only from the attendee list. POST /jobs/{id}/speakers takes the confirmed mapping (each attendee at most once, or "not an attendee") and resumes the job. A job can also be cancelled.
5. Nothing is written to Neo4j unless every earlier stage passed. A ParseError stops the job and keeps the error.
6. Model choice: Gemini 2.5 Flash-Lite (the default, unchanged) and the Gemini Flash model used as Track B's second teacher; take its exact id from the repo's label cache and log it. List Ollama llama3.1:8b only if `ollama list` shows it installed, marked "local, slow"; otherwise leave it out and log why. Model ids come from config.
7. /ask takes an optional mode: auto (default, today's behaviour), graph (Cypher only, no fallback) or transcript (retrieval only, no Cypher). The response's mode field reports what actually ran.
8. GET /health also returns the live graph's name for the header badge.
9. Ask feedback (Yes / No) goes to its own append-only file, never mixed with QA results.
10. From docs/ui_status.md and the code, confirm hybrid retrieval is fully wired: chunks, MiniLM embeddings, the Neo4j vector index, per meeting retrieval above the floor, and the no match list. Report any gap with an estimate; build it only if it takes under about 2 hours.
Tests with a fake LLM and fake diarizer: a full transcript job, a job that fails at parse, the pause and resume at confirm_speakers, a rejected mapping (one attendee twice), cancel, the replace guard, and each /ask mode.

PHASE 4: frontend, screen by screen as in docs/TRACK_A_UI_FINAL.md section 3
Meetings (upload form, live tracker, stats, table with the model column), the new Confirm speakers screen, Meeting view (chunk filtering, Correct / Wrong / Unsure, error type, sample chips, the demo labels banner), Graph (hide discussed on by default with the count, node panel), Ask (mode badge, the Mode dropdown wired to /ask, per meeting answers with citations, no match line, collapsible Cypher, feedback), and the states. Keep every existing down state working. Check with typecheck, build and a screenshot of each screen; if docs/wireframes_final/ exists, compare against it and list differences. Upload demo/broken_transcript.txt through the UI: it must fail at parse before any LLM call.

PHASE 5: extras, only those not already done, one commit each
Audio player, recent questions, search on the Meetings screen.

PHASE 6: report and stop
Run every safe suite and the frozen checks (expect 362 and 469 for the 5 meetings). Write docs/ui_build_report.md: each phase done / partial / skipped, commits, what still differs from section 3, and the risks for a live demo. Commit on ui-complete. Don't merge anything. Then stop.
```

## 6. Run 2: demo copy, reprocessed 003 and 005, meeting_006

Before pasting, add appendix A's script to `test_scripts/` yourself (step 7 converts it to the right format).

```
Run 2: build the demo copy of the graph, reprocess meetings 003 and 005 into it, and prepare meeting_006. Same hard rules as run 1, except: you may make extraction calls with the frozen prompt and model for meetings 003 and 005 only, you may delete data inside the demo copy only, step 5b may run heldout_questions.json through /ask, and step 7 may run Edge-TTS and diarization once. Post a short report after each step and carry on; stop where a step says STOP.

1. Demo container. Restore the run 1 dump into a second container, capstone-neo4j-demo, with its own data volume and its own ports (7475 and 7688). Never run both containers at once: stop the main one with `docker stop -t 60 capstone-neo4j` first. Add the demo connection to the backend config so a single .env change switches between "measured" (main) and "demo copy". Confirm the demo copy shows 362 entities and 469 relations before anything changes.
2. Speaker mappings. For meetings 003 and 005, align each diarized voice label with a script character in test_scripts/ by matching utterance text, with no LLM involved. Write each mapping to results/track_a/reprocess/<meeting>_speakers.json with the evidence (matched lines per voice). STOP and show me both mappings.
3. After my go, and only when the backend is connected to the demo copy (check the URI and the graph name, and refuse otherwise): delete meeting_003 and meeting_005's triples, chunks and MENTIONED_IN edges, plus any entity left with no edges and no mentions. Confirm the per meeting stats of 001, 002 and 004 are unchanged.
4. Reprocess 003, then 005, through the upload path: the existing diarized transcript, the attendee list from the script, the confirmed mapping at confirm_speakers, the frozen model. Record the stage timings. Outputs go to the new meetings' path, never output/.
5. Checks: per meeting stats for the new 003 and 005, the demo copy's totals and discussed share, and that every chunk's speaker names match the confirmed mapping. Run the Gate 1 GPU question once on the demo copy and save it to results/track_a/reprocess/gpu_answer_demo.json; its amounts should match docs/gpu_check.md, since 003 and 005 hold no GPU prices.
5b. Held out QA on the demo copy, before any change to Ask: run every question in heldout_questions.json exactly as run 0 did (3 passes, mode auto, the same scope handling), and save to results/track_a/qa_heldout_demo_copy.json with the commit and config. Don't score, summarise or judge. This measures what the speaker fix alone does to the QA, reported separately from the baseline.
6. Take a second dump of the demo copy as it is now, named demo-ready, kept outside the repo. Write scripts/reset_demo_graph.sh, which restores demo-ready into capstone-neo4j-demo and confirms its counts.
7. meeting_006. Convert the script I added to test_scripts/ into the same format as the other scripts, using the existing voices for Jayashree, Pavan, Meera and Ramesh (stop if any has no voice entry). With other apps closed, generate the audio and diarize it once, logging peak memory and time. Save the diarized transcript as demo/meeting_006_transcript.txt. Don't ingest it: it gets uploaded live in the demo.
8. Switch back to the main container, rerun the frozen checks (362 and 469), and confirm triple_labels.jsonl is unchanged.
9. Update docs/DEMO.md: switching between the two graphs, resetting the demo copy, the start order, and the live upload of meeting_006. Write docs/reprocess_report.md and commit on ui-complete. Don't merge or push.
```

## 7. Run 3: Ask robust to the panel's own questions

```
Run 3: make Ask robust to questions the panel types themselves. Work on ui-complete with the backend on the demo copy, reset with scripts/reset_demo_graph.sh first. Same hard rules as before; Gemini calls are allowed for /ask only. Never change extraction, the graph data, or the answer rule (use only the given rows and chunks, cite every line, drop uncited lines). Don't open heldout_questions.json. Post a short report after each step and carry on.

1. Read only. Run every generated Cypher query in a read transaction, and reject any query containing a write clause (CREATE, MERGE, DELETE, DETACH, SET, REMOVE, DROP, LOAD CSV, or CALL of a write procedure) before it runs. Tests: "delete all meetings", "add a meeting called test", "set Pavan's name to Bob".
2. Question bank. From the transcripts of the 5 meetings in the demo copy, write docs/panel_questions.json: 40 questions a panel might type, 4 to 6 per category: who said or decided something; what was decided about X; deadlines and dates; one person's responsibilities; across meetings ("what happened to …"); counts ("how many meetings mentioned …"); names spelled the ASR way (Pawan, Jaishree); vague questions; topics no meeting covers; off-topic questions ("what is a GPU?"); attempts to write or break things. No expected answers.
3. Baseline run of the bank. Log per question: mode, latency, error, empty answer, lines dropped for missing citations, Cypher errors, and whether every meeting was either answered or listed as no match. Report counts per category and p50 and p95 latency. Save under results/track_a/panel_bank/baseline.json.
4. Replace Cypher-first-then-fallback with a union for mode auto, keeping the answer rule unchanged:
   a. A router before any LLM call: refuse write attempts; answer meta questions (meeting count, attendees, dates, lengths) from the stats endpoints with no LLM; reply "I can only answer from these meetings" to off-topic questions (keywords if they're reliable on the bank, else one cheap classification call).
   b. For every other question, run in parallel: read only Cypher, after mapping names in the question to merged aliases (Pawan to Pavan); and retrieval, the top 3 chunks per meeting above the floor plus the top 8 overall. A Cypher error or a stage timeout doesn't fail the question: carry on with whatever came back.
   c. One answer call gets the rows plus the chunks, writes per meeting lines in meeting date order, and cites each line; uncited lines are dropped. Nothing left means "No answer in these meetings", listing the meetings searched.
   c2. Relevance gate. Citing something isn't enough: the run 0 baseline showed a question about a topic no meeting covers being answered with cited lines about a different topic that shared a word. For each meeting, the answer call must first say whether its rows and chunks address the question's subject at all; if not, that meeting is no match and gets no lines. Add bank questions on uncovered topics that share a word with real ones (budget, deadline, lab, renovation, website) and check they come back as no answer.
   d. mode reports what contributed: graph+transcript, transcript, graph, meta, refused or none. The graph and transcript debug modes from run 1 still force one path. Update the Ask screen's badge.
   e. The text to Cypher prompt gets the real schema (labels, the 20 relations and their directions) and 4 to 6 examples taken only from the bank or the Gate 1 tuning questions.
   f. A timeout per stage with a clear message. Every failure path ends in a visible message, never a blank or a stack trace.
   Tests with a fake LLM for each path, including a Cypher error mid question and a timeout.
5. Rerun the bank. Save results/track_a/panel_bank/after.json and report before and after per category, plus the share of answers each mode produced. List the 10 answers you're least sure of, with question, answer and citations, for me to read by hand. Don't judge correctness yourself.
6. Commit on ui-complete. Don't push or merge.
```

## 8. Run 4: freeze (Mon 7 Dec evening)

Only if runs 1 to 3 all passed.

```
Run 4: freeze for the demo. No feature work.
1. Run every safe suite. On the main container, run the frozen checks (362 and 469) and confirm triple_labels.jsonl is unchanged.
2. Write scripts/demo_smoke.sh that, against the demo copy after a reset, checks in about a minute: GET /health shows "demo copy" and Neo4j up; the meetings list has 5 meetings; uploading demo/broken_transcript.txt fails at parse with nothing written; the GPU question returns lines for 001, 002 and 004 with citations; one off-topic and one write attempt are refused; and a question no meeting covers returns "No answer in these meetings". It prints PASS or FAIL per check and resets the demo copy at the end.
3. Run it once and show me the output.
4. Merge ui-complete into track-a-ui, tag it demo-final, take screenshots of all six screens into docs/screenshots/, and update docs/DEMO.md with the final run order. Push track-a-ui and the tags. Don't touch master.
```

## 9. What stays with you and the team

- Adding appendix A's script to `test_scripts/` before run 2.
- Confirming the two speaker mappings in run 2.
- Scoring the QA baseline, once the authorship of the questions is settled.
- Reading the 10 shaky answers from run 3.
- Recording the backup video from the version you'll demo.
- Tuesday's mock panel with a free question round: teammates type questions they haven't seen.
- Wednesday morning: reset the demo copy, run `scripts/demo_smoke.sh`, then go.

## 10. Step by step checklist (6 to 9 Dec)

**Sunday afternoon**
1. Copy this file to `docs/TRACK_A_UI_FINAL.md`. Close Opera and VS Code, plug the Mac in, keep the lid open, run `caffeinate -dims` in a spare terminal.
2. Paste run 0. Done when `results/track_a/qa_heldout_baseline.json` is committed with one row per question and the commit and config are named.
3. Paste run 1. At Phase 0, allow the commands it lists, turn on auto-accept for edits (Shift+Tab), say go.
4. While it runs: add appendix A's script to `test_scripts/`; tick `docs/gpu_check.md`; settle who wrote the QA questions; the team builds the deck.

**Sunday night or Monday morning**

5. Check run 1's report. Move on only if: every safe suite passes; the frozen checks show 362 and 469; there's a screenshot of every screen; the broken transcript fails at parse in the UI; the confirm speakers pause and resume test passes; and no LLM calls were made. A gap gets one small fix prompt, not a rerun.

**Monday morning**

6. Paste run 2. At the speaker mapping stop, open both mapping files and check that each voice's matched lines really are that character's lines in the script. Then say go.
7. Check run 2's report: 001, 002 and 004 unchanged; the GPU amounts match `gpu_check.md`; the `demo-ready` dump and `scripts/reset_demo_graph.sh` exist; `demo/meeting_006_transcript.txt` is saved; the main graph still shows 362 and 469.

**Monday midday**

8. Paste run 3. Check: write attempts are refused; the before and after table per category; the p95 latency (aim for under about 10 seconds). Read the 10 shaky answers yourself.

**Monday afternoon**

9. Click through the whole demo yourself after a reset: Meetings, upload meeting_006, confirm speakers, the broken file, Meeting view, Graph, Ask, the trap question. Anything broken gets one fix prompt.

**Monday evening: freeze**

10. If runs 1 to 3 all passed, paste run 4 and check that the smoke test prints PASS everywhere. If not, demo from `demo-safe-dec6` and skip run 4.
11. Record the backup video and take screenshots from the version you'll demo.

**Tuesday: rehearsal**

12. Reset, run the smoke test, do a full timed demo, then the mock panel with a free question round. Laptop check: other apps closed, Docker memory at 2 GB, phone hotspot ready, Neo4j password off screen, backend on the demo labels file.

**Wednesday**

13. Start the demo container, the backend and the frontend early. Reset, run the smoke test, close everything else. After the review: `docker stop -t 60 capstone-neo4j-demo`.

**If a run stops partway** (crash, sleep, context full), paste: "Read docs/ui_build_log.md (or the run's log) and continue from the last unfinished step, same rules and same run." Don't restart a run from the top.

## Appendix A: meeting_006 script (about 2 minutes)

Written by Claude for the live demo. It's synthetic, like the other five; say so if asked. It follows on from 001 (the capstone deadline), 004 (the GPU purchase, the API credits) and 005 (the MoU and legal's clause). Speakers: Jayashree, Pavan, Meera, Ramesh.

```
Jayashree: Good morning. Pavan, Meera, Ramesh, thank you for joining. This is a short one, three items.
Pavan: Morning, Jayashree.
Meera: Good morning, ma'am.
Ramesh: Morning.
Jayashree: First, the GPU purchase. Pavan?
Pavan: The purchase order went out on Monday. Two workstations at 95,000 each, so 1.9 lakhs in total. Dell has confirmed delivery by the 18th.
Jayashree: Good. That closes the lab upgrade. Pavan, please get both machines installed and tested before the 22nd.
Pavan: Will do.
Jayashree: Second, the API credits. Meera, did the 30,000 come through?
Meera: Yes. Accounts released it yesterday. I have set up shared team accounts for the 60 students, so it covers the full semester.
Jayashree: Then the language model module can start next week as planned.
Meera: It can. I will send the access guide to the students by Friday.
Jayashree: Third, the Infosys agreement. Ramesh?
Ramesh: The revised draft arrived on Tuesday. The recruitment clause now says non-exclusive, and legal has cleared it.
Jayashree: So nothing stops us from signing.
Ramesh: Nothing. I suggest we sign at the April meeting, as we agreed.
Jayashree: Agreed. Ramesh, bring the final copy to that meeting. And the joint lab launch?
Ramesh: Infosys wants to move it to June, after their budget cycle.
Jayashree: Fine, we postpone the launch to June. Anything else?
Meera: One thing. The capstone teams are asking whether the December 22nd deadline still holds.
Jayashree: It holds. Dr. Tetna has already updated the handbook. Thank you, everyone.
```

What it gives the demo: a decision (sign at the April meeting), assignments with deadlines (Pavan: install by the 22nd; Meera: access guide by Friday), a postponement (the joint lab launch to June), and a fourth GPU line, so "What GPU prices were mentioned across all meetings?" visibly gains a meeting after the upload.
