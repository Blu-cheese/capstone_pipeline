# Before and after: five pipeline fixes

Built 2026-12-04 from saved files and git history only. There were no LLM calls and no re-runs, except running the parser alone on two tiny inputs (item 4).

- Where a number can't be traced to a file, the table says so.
- Commit hashes are in `capstone_pipeline` unless stated otherwise.
- **Unit warning:** the "before" and "after" numbers don't always come from the same corpus or run. The Source column says which.

| # | Item | Before | After | Source | What fixed it |
|---|---|---|---|---|---|
| 1 | Schema adherence (relation in the 20-type taxonomy) | **29.1%** (16/55), freeform re-run. The April original was 38.6% (17/44) | **100%** (85/85), schema-constrained | `results/adherence_table.md` (committed in `4ba3657`) | JSON-schema enum on the relation and entity types (`extractors/llm_extractor.py`, `CONSTRAINED_SYSTEM_PROMPT`, in `4ba3657`) |
| 2 | Placeholder speakers (`SPEAKER_n` extracted as an entity) | **170 of 385 (43%)**, Aug 30 diarized run before the fixes | **0** | Before: `results/PIPELINE_FIXES_AUG30.md` §1. After: that file's §4, and `results/track_a/GATE1_REPORT.md` §0 for the frozen graph | `preprocessing/speaker_naming.py`, in `4ba3657` |
| 3 | ASR name variants merged (e.g. Jaishree → Jayashree, Mira → Meera) | **Not traceable to a file** | **0** variant spellings as subject or object in the 469 frozen triples | `output/triples_meeting_00{1..5}.json` (`7cafd4f`, Aug 31) | Soundex matching against the roster, PERSON entities only (`preprocessing/entity_resolution.py`, `4ba3657`) |
| 4 | `Speaker N:` parser silent failure | **0 utterances, no error, exit 0**. Gate 1 code still had five silent failures | **Parses** (2 utterances). The five Gate 1 inputs are now **parsed or rejected loudly** with a typed `ParseError` | `app/backend/tests/test_parser_checks.py`, `results/track_a/GATE1_REPORT.md` §2, and the run below | `4ba3657` (Aug 30) added the `Speaker N:` layout; `86df8be` (Nov 23, spec §2.1) added the loud checks |
| 5 | GPU prices answer | Gate 1: **4 amounts** (2.2 lakhs three times, 1.9 lakhs once), with the misses and the error listed below | **4/4 runs pass all 7 checks** (temperature 0, mode `cypher+chunks`, 10 lines, 0 dropped) | Before: `results/track_a/GATE1_REPORT.md` §4. After: `results/track_a/gpu_check_summary.json` (`047358b`) | Hybrid retrieval behind `/ask` (`b00b531`, `008a8a4`), answer step at temperature 0 (`047358b`) |
| 5 now | GPU prices answer, Dec 4 (one `/ask`, frozen config) | (same before as row 5) | **10 lines, 0 dropped, mode `cypher+chunks`**. 10 rupee amounts: 001 75,000 and 3 lakhs; 002 1.12 lakhs, 4.5 lakhs, 2.2 lakhs twice; 004 1.12 lakhs, 95,000, 1.9 lakhs twice. 003 and 005 no match. Not scored here; hand check in `docs/gpu_check.md` | `results/track_a/gpu_answer_now.json` | Same as row 5; answer path unchanged since `047358b` |

## Notes per item

**1. Adherence.**
- Measured on meetings 001 and 002 in the April-era runs (the hand-written transcripts), n = 55 vs 85. `TRACK_A_UI_SPEC.md` §0 lists 100% taxonomy adherence among the frozen graph's paper numbers. I didn't check that against `graph_stats_frozen.json`.
- Entity-type violations were 0 in every run.
- Adherence measures label validity, not correctness: teacher-vs-gold agreement was about 37% on DialogRE.

**2. Placeholder speakers.**
- `PIPELINE_FIXES_AUG30.md` §1 gives "170 of 385 (43%)" but doesn't name the unit of 385. Quoted as written.
- After: §4 reports 0 `SPEAKER_n` nodes on the Aug 30 rerun graph (398 entities / 490 relations). Gate 1 found 0 `(?i)speaker.*` entities in the frozen graph (362 / 469), whose edges were written in the Aug 31 rerun.
- The fix has three safeguards:
  - a roster constraint;
  - assignment by elimination;
  - dropping the triples of any speaker still unresolved (0 dropped on the final run, down from 44).
- **The known speaker swaps come from this same step:** Kumar and Keshavan in meeting_003, Jayashree and Keshavan in meeting_005. In both meetings one speaker was assigned "by elimination" after the model's proposal was rejected by the roster (`PIPELINE_FIXES_AUG30.md` §2.3). 69 of 469 triples name the wrong person (`GATE2_REPORT.md`). They're also the 6 `speaker_misattribution` rows in the label sample.

**3. Name variants.**
- **Before not traceable:** `EntityResolver.aliases` only exists in memory during a run, and the raw pre-resolution names were never saved (`GATE1_REPORT.md` §5). No file records how many variant nodes existed before Soundex.
- `PIPELINE_FIXES_AUG30.md` §4 gives the reason Soundex was needed: Levenshtein similarity at the 0.85 threshold scores Jaishree/Jayashree 0.78 and Mira/Meera 0.60, so it can't merge them.
- **What the saved files show:**
  - the source windows of 79 frozen triples contain "Jaishree" and 30 contain "Mira";
  - no frozen triple has Jaishree, Mira, Pawan, Bhavan or Avan as its subject or object.

  Only Jaishree and Mira are documented as Soundex merges; the others are not attributed to it here.
- Known miss in the frozen graph: "Bosh" (ASR for Bosch) is a separate node (label row meeting_005:t055). That's an organisation, outside the PERSON-only scope.

**4. Parser.**
- **Before:** before `4ba3657` the parser knew only the legacy layout `SPEAKER 00 (0:00:01 - 0:00:05): text`. The minimal input `Speaker 0: Good morning.` / `Speaker 1: Morning, ma'am.` returned 0 utterances; the pipeline printed "No triples found" and exited 0. Source: `GATE1_REPORT.md` §2 and the docstring of `test_aug30_input_parses`.
- **Re-checked Dec 4, parser only** (`preprocessing.transcript_parser.parse_transcript`, no pipeline). That input now gives 2 utterances, `SPEAKER_0` and `SPEAKER_1`, with no error. So it is no longer a failing input.
- **Gate 1 found five more silent failures on the code of the time** (unlabelled `.srt`, double-space labels, name-labelled `.txt`, `.srt` without blank lines, mixed layouts). After `86df8be` each one either parses correctly or raises `ParseError`.
- **`demo/broken_transcript.txt`** is the mixed-layout case, Gate 1 row 5 and fixture F. On Gate 1 code, only the legacy line survived and both `Speaker N:` lines were silently dropped. Contents:
  ```
  SPEAKER 00 (0:00:01 - 0:00:05): Hello.
  Speaker 1: Hi there.
  Speaker 2: Hey.
  ```
  Running only the parser on it raises, exactly:
  ```
  preprocessing.transcript_parser.ParseError: broken_transcript.txt: only 2 of 3 lines (67%) parsed as a labelled speaker turn, need at least 90%
  reason:   low_parse_fraction
  failures: [{"check": "low_parse_fraction", "message": "only 2 of 3 lines (67%) parsed as a labelled speaker turn, need at least 90%"}]
  numbers:  {"utterances": 2, "speakers": 2, "speaker_ids": ["SPEAKER_1", "SPEAKER_2"], "unknown_speaker_utterances": 0, "lines_total": 3, "lines_parsed": 2, "parsed_fraction": 0.6667, "longest_utterance_chars": 9, "limits": {"min_speakers": 2, "min_parsed_fraction": 0.9, "max_utterance_chars": 1000}, "unparsed_examples": ["SPEAKER 00 (0:00:01 - 0:00:05): Hello."]}
  ```
  The parser now keeps the majority layout (2 lines), instead of switching the whole file to legacy as it did at Gate 1, and then refuses the file for being under 90% parsed.
- **Decision (autorun):** the spec asked for "the minimal failing transcript". The original Aug 30 input no longer fails, so the demo file is the Gate 1 `Speaker N:`-related input that did fail silently and now fails loudly. Logged in `docs/autorun_log.md`.

**5. GPU prices answer.**

The question, verbatim: "What GPU prices were mentioned across all meetings?"

- **Gate 1** (`GATE1_REPORT.md` §4, Nov 23, `query.py`, 2 Gemini calls): 20 graph rows. The answer stated four amounts:
  - 002: Pavan proposed buying two at 2.2 lakhs;
  - 002: Jayashree approved 2.2 lakhs for phase 1;
  - 004: 2.2 lakhs approved for Lab phase two;
  - 004: a purchase order for 1.9 lakhs.

  The same report's comparison table lists what it left out or got wrong:
  - 001's "about 3 lakhs total" (the row was there and dropped);
  - 002's "1.12 Lakhs per machine" and "4.5 lakhs" (not in the graph);
  - 004's "95,000" (not in the graph);
  - 004's "approved 2.2 lakhs", where the speaker said *planned* (an extraction error carried into the answer).

  The answer step saw only triples, never transcript text.
- **After** (`gpu_check_summary.json`, scored by `app/backend/scripts/gpu_check.py` at `047358b`): all 4 runs pass the 7 fixed checks.
  - The checks: 001 75,000 or about 3 lakhs; 002 1.12 lakhs per machine; 002 2.2 lakhs approved for phase 1; 004 95,000 per machine; 004 1.9 lakh purchase order; 005 no match; no "004 2.2 lakhs approved" claim.
  - Nice-to-haves: "002 4.5 lakh total" passes, "004 planned 2.2 lakhs" doesn't.
  - Adithya's hand check against the transcripts is still pending (Phase 3 builds the sheet).
- These are the files' own records; this document does not score either answer. The Gate 1 answer was never run through `gpu_check.py`.
- The answer prompt was later tried with a per-meeting gate. It failed the check 0/4 (`gpu_check_gate_summary.json`, `d35fff6`) and was reverted (`6a857b6`).
