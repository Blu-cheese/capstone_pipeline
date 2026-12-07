# Track A run 3 report: Ask robust to the panel's own questions

Run 3 of `docs/TRACK_A_UI_FINAL.md` section 7, with the additions pasted on 7 Dec 2026. Branch `ui-complete`, from `7955073`. Nothing merged or pushed. The step-by-step log, with every decision, is `docs/ask_robustness_log.md`. The run was paused once at Adithya's request (WIP commit `526fd74`) and resumed.

## Steps

| Step | Status | Commits |
|---|---|---|
| 1. Read only | done | `c913659` |
| 2. Question bank (48) | done | `7023c5c` |
| 3. Baseline | done | `3e759dc` (runner), `dcf2883` |
| 4. Union, router, relevance gate, timeouts | done, with one known regression (the GPU question, below) | `526fd74` (WIP), `089cbed` |
| 5. After, comparison, 10 answers to read | done | `9331395`, `29c497c`, `efcd5d2`, `daf5b5f`, `deec922`, `f766722` |
| 6. Wrap up | done | this commit |

## What changed in Ask

- **Read only:** generated Cypher with a write clause (CREATE, MERGE, DELETE, DETACH, SET, REMOVE, DROP, FOREACH, LOAD CSV, CALL of a write procedure, admin words) is rejected before it reaches Neo4j and is never "repaired"; the question carries on without graph rows. The read transaction stays as a second guard. `test_live_generated_write_is_rejected` is back on and runs only against the demo copy.
- **Router, before any LLM call:** write attempts and attempts at the instructions are refused with a plain message; meta questions (how many meetings, who attended, dates, lengths, which meetings someone spoke in) are answered from the meeting list in about 30 ms; everything else goes on. A cheap Flash-Lite **topic check** (decision: keywords would only pass the bank by being written for it) runs in parallel with the search and answers off-topic questions with "I can only answer from these meetings".
- **Union:** read-only Cypher (names mapped first: Pawan→Pavan, Jaishree/Jai Sri→Jayashree, Mira→Meera, Qumar→Kumar, Tetna→Chetana) and retrieval (top 3 chunks per meeting above the floor plus the top 8 overall) run together; an error or timeout in either doesn't fail the question and shows a notice.
- **One answer call, answer rule unchanged** (only the given material, one cited utterance per line, uncited lines dropped), with the material grouped by meeting, meetings in date order, at most 5 lines per meeting and 20 in all, and "No answer in these meetings: …" when nothing is left.
- **Relevance gate:** the model names the asked subject, then per meeting quotes the words in that meeting's material that name it, and gives a verdict. A meeting counts only if (1) the model says it's on subject, (2) its quoted words really are in that meeting's material, and (3) that meeting's material contains a distinctive word of the subject (generic words like budget, cost, deadline, lab, website don't count). Calibrated on the Gate 1 tuning questions only, never the bank.
- **Mode** says what contributed: graph+transcript, graph, transcript, meta, refused, none. The Graph only / Transcript only debug modes still force one path.
- **Cypher prompt:** the CLI's rules plus the real schema (labels, the 20 relations with direction and typical types counted on the demo copy, the people and the spellings the graph stores, the live meetings) and 5 examples from the Gate 1 tuning questions. The CLI's own prompt is untouched.
- **Timeouts and failures:** topic 6 s, Cypher 9 s, retrieval 8 s (in parallel), answer 12 s: worst case about 21 s. A cut-off or unreadable answer is reported as a failed answer step, not as "No answer". /ask returns a clean message instead of a stack trace; the page gives up after 45 s with a message.
- **Also:** MiniLM loads at backend start (background) and /health reports `retrieval_model_loaded`.

## Before and after (48 questions, once each, demo copy at demo-ready)

Before: `results/track_a/panel_bank/baseline.json` (code `3e759dc`). After: `after.json` (code `deec922`). Counts, not correctness.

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
- After, the 12 empty answers are exactly the 4 uncovered-topic, 4 off-topic and 4 write/break questions. All 36 questions that searched the meetings got cited lines, with every meeting answered or listed as no match. Before, all 4 uncovered-topic questions got cited lines (19), and "What is a GPU?" got 8.
- **Four intermediate after runs are kept** (`after_v1` to `after_v4`): each showed one mechanical problem, fixed before the next (a cut-off answer shown as "No answer"; an instruction word taken as the subject; a paraphrased quote rejected; two broad questions timing out). **Caveat:** these fixes were chosen after seeing bank runs, so the final run isn't fully independent of the bank. None changed the answer rule or what the gate means.

## The GPU question (the old showcase)

On the final code, once (`gpu_check_final.json`), scored with `gpu_check.score`: **fails** '004 1.9 lakh purchase order', '005 no match'; passes '001 75,000/workstation or ~3 lakhs total', '002 1.12 lakhs per machine', '002 2.2 lakhs approved for phase 1', '004 95,000 per machine', 'no '004 2.2 lakhs approved' claim'. Lines:

- meeting_001 (answered): The best one is Dell at 75,000 per workstation.
- meeting_002 (answered): New quotes are coming in at about 1.12 Lakhs per machine.; For four machines, it comes to 4.5 lakhs.; Buy two now at 2.2 lakhs, two more next quarter.; Approved for 2.2 lakhs for phase 1 procurement.
- meeting_003 (answered): 2.2 lakhs approved for Phase 1.
- meeting_004 (answered): Total spend was 2.2 lakhs, exactly the approved figure.; The same machine that quoted 1.12 locks in December is now 95,000.; Two machines come to 1.9 locks.
- meeting_005 (answered): No cost to us.

004's purchase-order line is in the material the answer call saw, and the model leaves it out on its own (corrected Dec 7: the 5-line cap wasn't binding, since 004 got 3 lines; see the next section). 005's line is the free NVIDIA GPU workshop. On the pre-run-3 Ask (`7955073`, demo copy) the same question passed the GPU check.

## GPU question: targeted fix tried and reverted (Dec 7, about 15 minutes)

**Result: acceptance (a) failed in both attempts, so the fix is reverted.** Ask is run 3's code again: `ask.py` and `test_ask.py` are byte-identical to `4ae9f2a`. **The demo now leads with a different question**, P18, which passes cleanly 3 times. Full log: `docs/ask_robustness_log.md`, "GPU question: one targeted fix".

**Diagnosis, from the saved runs (no calls):**

- **004's quote didn't fail any check.** 0 lines were dropped as uncited or off subject in all 4 saved GPU runs. 004 answered every time, and its "1.9 locks" lines went through verbatim. The purchase-order utterance (u038, "Raise the phase to purchase order for 1.9 lakhs.") was in the material, in chunk `meeting_004:w03`, and the model never wrote a line for it. The same happened to 002's "Approved for 2.2 lakhs for phase 1 procurement." in the runs before the cap.
  - Lines have no quote check at all: a line needs a cite id that's in the material, and its quote is the transcript utterance, taken by id.
  - The only words-against-transcript check is the gate's evidence check. None of the 23 times it overruled the model involved an amount spelling.
- **005 got in on "GPU" in its material**, with notes "No cost" and the cited "No cost to us.". Nothing checked that a price question's evidence states a price.
- **003's "2.2 lakhs approved for Phase 1." is right by the material.** It answers Kumar's "With what budget?" after "How many GPUs exactly?". It's the same fact as the 002 line your scorer requires, and `gpu_check.score` doesn't require 003 to be no match. No general rule can drop one and keep the other.

**The fix (`5c1072e`, then `b5a011c`):**

- an amount rule: a price, cost or budget question keeps a meeting only if one of its cited utterances states an amount;
- evidence matching that reads "locks" and "lacs" as lakhs, and number words as digits;
- rule 4 reworded twice: first "a figure stated again in another role is a separate statement", then "for amounts this includes quotes, totals, approved budgets, orders, plans and actual spending".

**The 3-run checks** (identical within each version):

| version | lines | 003 / 005 | 002 approval | 004 purchase order | `gpu_check.score` |
|---|---|---|---|---|---|
| run 3 final (`gpu_check_final.json`) | 10 | answered / answered | yes | no | fail (004 order, 005) |
| fix v1 (`gpu_check_fix_v1.json`) | 7 | no match / no match | **no** | no | fail (002 approval, 004 order) |
| fix v2 (`gpu_check_fix_v2.json`) | 5 | no match / no match | **no** | no | fail (002 approval, 004 order) |

Each rewording got 003 and 005 out (the model itself said "none"; the amount rule never had to fire), but cost 002's approval line. Spelling out what an amount includes made the model *more* selective, and further rewording would be tuning to one question. So the cause is the answer model's own selection under run 3's structure (per-meeting notes and statements). The pre-run-3 prompt was a flat list of lines that said "report every specific figure", and it got all of them. The bank rerun (acceptance b) was not run, because (a) failed first.

**Kept from the attempt:** the diagnosis, both runs, and `app/backend/scripts/gpu_check_http.py` (the GPU question through the running backend, scored with `gpu_check.score`).

**The new showcase: P18, "How did the capstone phase one timeline change across meetings?"** It's from the bank's "across" category, and the bank's final run gave it 11 lines from all 5 meetings with nothing dropped. I ran it 3 times on the reverted code, demo copy reset (`results/track_a/panel_bank/showcase_P18_run3code.json`):

- identical cited lines all 3 times, 3.6 to 4.8 s;
- 11 lines, all 5 meetings, 0 dropped, nothing overruled by the gate;
- each line is its cited utterance verbatim;
- all 11 speakers match the TTS scripts.

The story runs 12 → 14 weeks and December 8 → December 22 (001), then the new deadline (002), then the board's change restated in 003, 004 and 005. meeting_006's script ends on whether the December 22nd deadline still holds ("It holds."), so P18 should gain a sixth meeting after the live upload (expected, not checked). `docs/DEMO.md`'s Ask section is updated to this.

**Later (run 4, Dec 8): not quite identical every time.** 12 runs on the demo copy, same code. 11 gave these 11 lines. One browser run got a slightly different Cypher query (54 rows, not 52) and 16 lines: same story, all 5 meetings, every line cited. Details in `docs/freeze_log.md`, step 4.

## The 10 answers I'm least sure of (for Adithya to read; not judged here)

Ranked by stated signals only (lines kept where none were expected, the gate overruling the model, evidence that only quotes a figure, speaker questions in the reprocessed meetings, vague questions with many lines, big changes in which meetings answered). Full data: `results/track_a/panel_bank/compare.json` → `least_sure`.

### P35 (vague): Summarise the meetings.

Mode graph+transcript. Why listed: vague question, 21 lines; answered meetings changed [] -> ['meeting_001', 'meeting_002', 'meeting_003', 'meeting_004', 'meeting_005'].

- meeting_001: Let's get started with the new elective proposal from Ramesh. (cites meeting_001#u003, Jayashree 00:09: "Let's get started with the new elective proposal from Ramesh.")
- meeting_001: So, I've drafted the syllabus for Applied Deep Learning. (cites meeting_001#u005, Ramesh 00:16: "So, I've drafted the syllabus for Applied Deep Learning.")
- meeting_001: I'm proposing it as a sixth semester elective. (cites meeting_001#u007, Ramesh 00:26: "I'm proposing it as a sixth semester elective.")
- meeting_001: with machine learning as the prerequisite. (cites meeting_001#u008, Ramesh 00:29: "with machine learning as the prerequisite.")
- meeting_001: I'll focus on vision transformers and image generation. (cites meeting_001#u014, Ramesh 00:48: "I'll focus on vision transformers and image generation.")
- meeting_002: Ramesh, assigned to Syllabus submission. (cites meeting_002#u002, Jayashree 00:06: "Ramesh, start with the syllabus submission.")
- meeting_002: It's part of the Board of Studies agenda. (cites meeting_002#u003, Ramesh 00:11: "Submitted to the Board of Studies on time.")
- meeting_002: The Board of Studies discussed the syllabus submission. (cites meeting_002#u004, Ramesh 00:14: "They reviewed it yesterday.")
- meeting_003: the curriculum revision for the AI and ML program. (cites meeting_003#u003, Keshavan 00:08: "First item, the curriculum revision for the AI and ML program.")
- meeting_003: Jaishree, please present. (cites meeting_003#u004, Keshavan 00:13: "Jaishree, please present.")
- meeting_003: So, the department has proposed three major changes. (cites meeting_003#u006, Jayashree 00:18: "So, the department has proposed three major changes.")
- meeting_003: First, replacing the data mining elective with a new course called Applied Deep Learning. (cites meeting_003#u007, Jayashree 00:22: "First, replacing the data mining elective with a new course called Applied Deep Learning.")
- meeting_003: Second, Updating the NLP course syllabus to include large language models. (cites meeting_003#u008, Jayashree 00:29: "Second, Updating the NLP course syllabus to include large language models.")
- meeting_004: The new NLP syllabus has students fine-tuning and calling hosted models. (cites meeting_004#u030, Meera 01:36: "The new NLP syllabus has students fine-tuning and calling hosted models.")
- meeting_004: 40,000 rupees would cover a full semester for 60 students. (cites meeting_004#u031, Meera 01:41: "40,000 rupees would cover a full semester for 60 students.")
- meeting_004: I'll restructure the assignment to be team-based rather than individual. (cites meeting_004#u035, Meera 01:57: "I'll restructure the assignment to be team-based rather than individual.")
- meeting_005: The Capstone Framework. (cites meeting_005#u082, Keshavan 04:49: "The Capstone Framework.")
- meeting_005: We extended phase 1 to 14 weeks in January. (cites meeting_005#u083, Keshavan 04:51: "We extended phase 1 to 14 weeks in January.")
- meeting_005: One, raised by Meera. (cites meeting_005#u085, Jayashree 04:58: "One, raised by Meera.")
- meeting_005: We propose adding a comparison matrix. (cites meeting_005#u088, Jayashree 05:10: "We propose adding a comparison matrix.")
- meeting_005: I've seen the draft rubric. (cites meeting_005#u090, Priya 05:22: "I've seen the draft rubric.")

### P33 (vague): What's going on with the lab?

Mode graph+transcript. Why listed: evidence only quotes a figure in meeting_003; vague question, 16 lines; answered meetings changed ['meeting_001', 'meeting_002', 'meeting_003', 'meeting_004', 'meeting_005'] -> ['meeting_001', 'meeting_002', 'meeting_003', 'meeting_004'].

- meeting_001: Pavan, the lab situation. (cites meeting_001#u025, Jayashree 01:23: "Pavan, the lab situation.")
- meeting_001: So we have 8 workstations in AI lab 2. (cites meeting_001#u026, Pavan 01:27: "So we have 8 workstations in AI lab 2.")
- meeting_001: Only 4 have GPUs. (cites meeting_001#u027, Pavan 01:30: "Only 4 have GPUs.")
- meeting_001: For the new elective, we'll need at least 4 more GPU-enabled machines. (cites meeting_001#u028, Pavan 01:33: "For the new elective, we'll need at least 4 more GPU-enabled machines.")
- meeting_001: So about 3 lakhs total for the upgrade. (cites meeting_001#u031, Pavan 01:44: "So about 3 lakhs total for the upgrade.")
- meeting_002: Pavan, the lab upgrade. (cites meeting_002#u022, Jayashree 01:13: "Avan, the lab upgrade.")
- meeting_002: Ma'am, there's a problem. (cites meeting_002#u023, Pavan 01:16: "Ma'am, there's a problem.")
- meeting_002: The GPU prices have gone up significantly in the last two weeks. (cites meeting_002#u024, Pavan 01:18: "The GPU prices have gone up significantly in the last two weeks.")
- meeting_002: For four machines, it comes to 4.5 lakhs. (cites meeting_002#u029, Pavan 01:37: "For four machines, it comes to 4.5 lakhs.")
- meeting_002: About one and a half lakh over our approved budget. (cites meeting_002#u030, Pavan 01:41: "About one and a half lakh over our approved budget.")
- meeting_003: The lab has enough GPUs for fine-tuning experiments. (cites meeting_003#u044, Jayashree 02:47: "The lab has enough GPUs for fine-tuning experiments.")
- meeting_004: The lab phase two (cites meeting_004#u002, Jayashree 00:04: "The lab phase two, the enforces agreement and the elective rollout.")
- meeting_004: Ma'am, phase one is complete. (cites meeting_004#u004, Pavan 00:13: "Ma'am, phase one is complete.")
- meeting_004: Two workstations delivered on the 14th, installed and running. (cites meeting_004#u005, Pavan 00:15: "Two workstations delivered on the 14th, installed and running.")
- meeting_004: Total spend was 2.2 lakhs, exactly the approved figure. (cites meeting_004#u006, Pavan 00:20: "Total spend was 2.2 lakhs, exactly the approved figure.")
- meeting_004: We had to add a dedicated line. (cites meeting_004#u010, Pavan 00:34: "We had to add a dedicated line.")

### P30 (speaker_fix): Who objected to removing Data Mining at the January Board meeting?

Mode graph+transcript. Why listed: speaker question in a reprocessed meeting; answered meetings changed ['meeting_003'] -> ['meeting_003', 'meeting_005'].

- meeting_003: Why are we removing data mining? (cites meeting_003#u011, Kumar 00:43: "Why are we removing data mining?")
- meeting_003: That doesn't mean we remove it. (cites meeting_003#u015, Kumar 01:00: "That doesn't mean we remove it.")
- meeting_003: I'm not convinced. (cites meeting_003#u024, Kumar 01:28: "I'm not convinced.")
- meeting_005: Which means removing data mining entirely loses content that nothing else covers. (cites meeting_005#u013, Kumar 00:49: "Which means removing data mining entirely loses content that nothing else covers.")
- meeting_005: Yes, and I now agree with Priya. (cites meeting_005#u017, Kumar 01:07: "Yes, and I now agree with Priya.")

### P31 (speaker_fix): Who reported that the Infosys memorandum was not signed yet?

Mode graph+transcript. Why listed: speaker question in a reprocessed meeting; answered meetings changed ['meeting_005'] -> ['meeting_004', 'meeting_005'].

- meeting_004: They want it signed before the board meets on February 28th. (cites meeting_004#u088, Ramesh 05:15: "They want it signed before the board meets on February 28th.")
- meeting_004: Ramesh, target March 10 for the draft, and if it slips we present the status rather than the signature. (cites meeting_004#u090, Jayashree 05:22: "Ramesh, target March 10 for the draft, and if it slips we present the status rather than the signature.")
- meeting_005: It is not signed yet. (cites meeting_005#u042, Jayashree 02:34: "It is not signed yet.")
- meeting_005: So we are not signing today. (cites meeting_005#u052, Keshavan 03:13: "So we are not signing today.")
- meeting_005: Jaishree, present the signature at the April meeting. (cites meeting_005#u053, Keshavan 03:16: "Jaishree, present the signature at the April meeting.")
- meeting_005: Do not let the department sign anything before legal clears the revised clause. (cites meeting_005#u054, Keshavan 03:20: "Do not let the department sign anything before legal clears the revised clause.")
- meeting_005: Jaishree, you owe us the Infosys signature and the Bosch response. (cites meeting_005#u131, Keshavan 07:51: "Jaishree, you owe us the Infosys signature and the Bosch response.")

### P29 (speaker_fix): Who asked Kumar to prepare a justification for keeping Data Mining?

Mode graph. Why listed: speaker question in a reprocessed meeting.

- meeting_003: Kumar, can you prepare a brief justification for keeping data mining by next meeting? (cites meeting_003#u028, Keshavan 01:42: "Kumar, can you prepare a brief justification for keeping data mining by next meeting?")
- meeting_005: Kumar, you were preparing a justification for retaining data mining. (cites meeting_005#u004, Keshavan 00:10: "Kumar, you were preparing a justification for retaining data mining.")

### P32 (speaker_fix): Who said the Bosch proposal should be postponed formally?

Mode graph+transcript. Why listed: speaker question in a reprocessed meeting.

- meeting_003: Bosch 3rd since embedded isn't our primary focus area. (cites meeting_003#u135, Keshavan 08:10: "Bosch 3rd since embedded isn't our primary focus area.")
- meeting_005: Jaishree, send a holding response this week. (cites meeting_005#u077, Keshavan 04:33: "Jaishree, send a holding response this week.")
- meeting_005: Say we're interested but cannot commit resources this academic year. (cites meeting_005#u078, Keshavan 04:36: "Say we're interested but cannot commit resources this academic year.")
- meeting_005: Postpone it formally rather than let it lapse. (cites meeting_005#u079, Keshavan 04:41: "Postpone it formally rather than let it lapse.")

### P39 (uncovered): Which equipment was ordered for the chemistry lab?

Mode none. Why listed: answered meetings changed ['meeting_001', 'meeting_002', 'meeting_004'] -> []. Message: No answer in these meetings: meeting_001, meeting_002, meeting_003, meeting_004, meeting_005.


### P02 (who): Who proposed splitting the GPU purchase into two phases?

Mode graph+transcript. Why listed: answered meetings changed ['meeting_002'] -> ['meeting_002', 'meeting_003', 'meeting_004'].

- meeting_002: Buy two now at 2.2 lakhs, two more next quarter. (cites meeting_002#u036, Pavan 02:01: "Buy two now at 2.2 lakhs, two more next quarter.")
- meeting_002: I prefer option 1. (cites meeting_002#u039, Jayashree 02:14: "I prefer option 1.")
- meeting_002: Splitting the purchase. (cites meeting_002#u040, Jayashree 02:17: "Splitting the purchase.")
- meeting_002: Approved for 2.2 lakhs for phase 1 procurement. (cites meeting_002#u043, Jayashree 02:26: "Approved for 2.2 lakhs for phase 1 procurement.")
- meeting_003: 2.2 lakhs approved for Phase 1. (cites meeting_003#u049, Jayashree 03:01: "2.2 lakhs approved for Phase 1.")
- meeting_003: Phase 2 will be requested next quarter. (cites meeting_003#u050, Jayashree 03:06: "Phase 2 will be requested next quarter.")
- meeting_004: Total spend was 2.2 lakhs, exactly the approved figure. (cites meeting_004#u006, Pavan 00:20: "Total spend was 2.2 lakhs, exactly the approved figure.")
- meeting_004: Two machines come to 1.9 locks. (cites meeting_004#u022, Pavan 01:10: "Two machines come to 1.9 locks.")
- meeting_004: Raise the phase to purchase order for 1.9 lakhs. (cites meeting_004#u038, Jayashree 02:04: "Raise the phase to purchase order for 1.9 lakhs.")

### P09 (dates): When is the new deadline for capstone phase one?

Mode graph+transcript. Why listed: answered meetings changed ['meeting_001', 'meeting_002', 'meeting_003'] -> ['meeting_001', 'meeting_002', 'meeting_003', 'meeting_004', 'meeting_005'].

- meeting_001: I've received emails from four teams saying the phase one deadline is too tight. (cites meeting_001#u043, Jayashree 02:24: "I've received emails from four teams saying the phase one deadline is too tight.")
- meeting_001: What if we extended it to 14 weeks? (cites meeting_001#u048, Ramesh 02:42: "What if we extended it to 14 weeks?")
- meeting_001: Phase 1 is now 14 weeks. (cites meeting_001#u054, Jayashree 02:58: "Phase 1 is now 14 weeks.")
- meeting_001: Their new deadline is December 22nd instead of December 8th. (cites meeting_001#u061, Jayashree 03:20: "Their new deadline is December 22nd instead of December 8th.")
- meeting_002: The new deadline is December 22nd. (cites meeting_002#u050, Meera 02:50: "The new deadline is December 22nd.")
- meeting_002: If they don't submit by December 22nd, they fail Phase 1 and redo it next semester. (cites meeting_002#u057, Jayashree 03:16: "If they don't submit by December 22nd, they fail Phase 1 and redo it next semester.")
- meeting_003: Phase 1 is now 14 weeks instead of 12. (cites meeting_003#u083, Jayashree 05:07: "Phase 1 is now 14 weeks instead of 12.")
- meeting_004: The board changed phase 1 to 14 weeks. (cites meeting_004#u095, Jayashree 05:44: "The board changed phase 1 to 14 weeks.")
- meeting_005: We extended phase 1 to 14 weeks in January. (cites meeting_005#u083, Keshavan 04:51: "We extended phase 1 to 14 weeks in January.")

### P16 (person): What does Kumar owe the Board?

Mode graph+transcript. Why listed: answered meetings changed [] -> ['meeting_003', 'meeting_005'].

- meeting_003: Kumar, can you prepare a brief justification for keeping data mining by next meeting? (cites meeting_003#u028, Keshavan 01:42: "Kumar, can you prepare a brief justification for keeping data mining by next meeting?")
- meeting_003: Kumar, data mining decision goes to next meeting. (cites meeting_003#u080, Keshavan 04:55: "Kumar, data mining decision goes to next meeting.")
- meeting_005: Kumar, you were preparing a justification for retaining data mining. (cites meeting_005#u004, Keshavan 00:10: "Kumar, you were preparing a justification for retaining data mining.")
- meeting_005: Kumar, that reverses our January decision to replace the course. (cites meeting_005#u029, Keshavan 01:57: "Kumar, that reverses our January decision to replace the course.")

## Wrap-up checks

| Suite | Result | Where |
|---|---|---|
| backend `test_ask` (all 20 functions, live part included) | 190 passed | demo copy |
| backend `test_parser_checks`, `test_labels` | 39, 29 passed | demo copy |
| pipeline `test_parsers`, `test_pipeline_fixes`, `test_labeller`, `test_track_a_guards`, `test_harness`, `test_conditions`, `test_final_packet`, `test_fkd` | 39, 87, 59, 54, 16, 116, 120, 59 passed | (graph-independent) |
| backend `test_frozen_stats`, `test_guards`, `test_jobs`, `test_api` | 16, 61, 94, 25 passed | measured graph (switched as DEMO.md section 0 says, then back) |
| frontend typecheck, build | pass, pass | |

- `test_pipeline_fixes` first failed once: a bare `open()` in the new `test_ask` code (repo rule: always an encoding). Fixed.
- On the measured graph the frozen check still holds (362 / 469, 8/8).
- **Demo copy counts match demo-ready** (371 / 476, every meeting) after the last reset. **Both label files unchanged** (`d5615186…938e`). Ask is read-only; nothing else wrote to the graph.

## Remaining risks for live questions

1. **The GPU question fails the GPU check** (above). The targeted fix didn't hold and was reverted (section above). `docs/DEMO.md` now leads with P18 and says not to lead with the GPU question; if a panelist asks it, the lines are cited and mostly right, and the 005 line is the workshop's cost.
2. **The gate trades recall for precision**, and Flash-Lite's verdicts vary from run to run: across the four intermediate runs the same question sometimes lost or gained a meeting. Broad answers are capped at 5 lines per meeting (20 in all), so they show a subset, most informative first.
3. **Loading MiniLM can take minutes on this Mac** under memory pressure (131 s for `import torch` alone, 401 s for MiniLM in one fresh process). The backend now loads it at start; before the panel arrives, check that `/health` says `retrieval_model_loaded: true`. Until then, transcript search times out after 8 s and answers come from the graph only, with a notice.
4. **Latency:** p95 4.45 s on the bank; worst case about 21 s by design. The slowest are broad questions about one person.
5. **Meta answers** use the people who speak in each recording as "attendees", and the recording's length; they cite the meeting list, not an utterance.
6. **The topic check fails open:** if it errors or times out, the question is treated as about the meetings (a notice says so). Refusing instruction attempts is keyword-based; a new phrasing goes through the union, which is read-only anyway.
7. **Uncovered topics** depend on the subject's distinctive word not appearing in a meeting. A question about something unrelated that happens to share a distinctive word with a real meeting (not only a generic one) can still be answered from it.
8. **The backend test suites** that read the live graph (`test_frozen_stats`, `test_guards`, `test_jobs`, `test_api`) pass only on the measured graph; run them after switching back.

## State at the end

- Only `capstone-neo4j-demo` runs, at demo-ready; `.env` has `TRACK_A_GRAPH=demo`; the `ui-complete` backend runs on :8000 against the demo copy with MiniLM loaded. Vite is off (start it with `npm run dev`).
- Nothing merged or pushed.
- After the GPU fix attempt (Dec 7): same state, backend restarted on run 3's code (`293d66d`, `ask.py` = `4ae9f2a`), demo copy reset to demo-ready.
