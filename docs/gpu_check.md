# GPU prices answer: hand-check sheet

**10 rupee amounts in today's answer.** All 10 trace to a cited transcript line and a matching script sentence. **Two are flagged:** meeting_004's "1.12 lakhs" and "1.9 lakhs" (rows 7 and 9), where the cited transcript says "locks".

- **Question:** "What GPU prices were mentioned across all meetings?", the Gate 1 wording, verbatim (`results/track_a/GATE1_REPORT.md` §4).
- **Answer:** one `POST /ask` on 2026-12-04 06:42 UTC, saved in full to `results/track_a/gpu_answer_now.json`.
- **Frozen config:** `gemini-2.5-flash-lite`, answer temperature 0, similarity floor 0.30, top 5 per meeting. The answer path (`ask.py`, `query.py`, prompts, config values) is unchanged since `047358b`, the commit that passed the 4-run GPU check.
- **Result shape:** mode `cypher+chunks`, 10 answer lines, 0 dropped as uncited. Meetings 003 and 005 are no match ("graph facts and excerpts did not answer the question").

## How each column was filled

Nothing in the answer, prompt or config was changed to make anything match.

- **Cited utterance:** the `citation` on the answer line (utterance id, speaker as the app shows it, timestamp). In every row the citation's `quote` equals the transcript utterance exactly.
- **Transcript line:** the cue in `test_data/processed/meeting_00N.srt`, the diarized transcript the graph was built from, with its raw `Speaker N:` label. The speaker names in the cited-utterance column come from the Gate 1 speaker map.
- **Script line:** `test_scripts/script_0N_*.txt`, the text that Edge-TTS read aloud. Found by word-overlap matching on the quote, then checked: the same sentence and the same speaker in every row. The scripts spell most amounts in words.
- **Flag:** the amount as written in the answer line does not appear literally in the cited transcript line.

## Amounts

| # | Meeting | Amount in answer | Answer line | Cited utterance | Transcript line (`.srt`) | Script line | Flag | Checked by Adithya |
|---|---|---|---|---|---|---|---|---|
| 1 | 001 | 75,000 | Dell workstations were quoted at 75,000 per workstation. | `meeting_001#u030`, Pavan, 01:40 | cue 31, 00:01:40,260: "Speaker 1: The best one is Dell at 75,000 per workstation." | `script_01_department_meeting.txt:42-43`, PAVAN: "The best one is Dell at 75,000 per workstation." | | |
| 2 | 001 | 3 lakhs | The total cost for the upgrade was estimated at 3 lakhs. | `meeting_001#u031`, Pavan, 01:44 | cue 32, 00:01:44,360: "Speaker 1: So about 3 lakhs total for the upgrade." | `script_01…:43`, PAVAN: "So about 3 lakhs total for the upgrade." | | |
| 3 | 002 | 1.12 Lakhs | New quotes for GPUs are coming in at about 1.12 Lakhs per machine. | `meeting_002#u026`, Pavan, 01:27 | cue 27, 00:01:26,680: "Speaker 1: New quotes are coming in at about 1.12 Lakhs per machine." | `script_02_department_followup.txt:42-43`, PAVAN: "…about one point one two lakhs per machine." | | |
| 4 | 002 | 4.5 lakhs | For four machines, the cost comes to 4.5 lakhs. | `meeting_002#u029`, Pavan, 01:37 | cue 30, 00:01:37,320: "Speaker 1: For four machines, it comes to 4.5 lakhs." | `script_02…:47`, PAVAN: "For four machines, it comes to four point five lakhs." | | |
| 5 | 002 | 2.2 lakhs | Two GPUs can be bought now at 2.2 lakhs. | `meeting_002#u036`, Pavan, 02:01 | cue 37, 00:02:01,300: "Speaker 1: Buy two now at 2.2 lakhs, two more next quarter." | `script_02…:55-56`, PAVAN: "Buy two now at two point two lakhs, two more next quarter." | | |
| 6 | 002 | 2.2 lakhs | 2.2 lakhs was approved for phase 1 procurement. | `meeting_002#u043`, Jayashree, 02:26 | cue 44, 00:02:25,840: "Speaker 0: Approved for 2.2 lakhs for phase 1 procurement." | `script_02…:62`, JAYASHREE: "Approved for two point two lakhs for phase one procurement." | | |
| 7 | 004 | 1.12 lakhs | The same machine that quoted 1.12 lakhs in December is now 95,000. | `meeting_004#u021`, Pavan, 01:05 | cue 22, 00:01:05,120: "Speaker 3: The same machine that quoted 1.12 **locks** in December is now 95,000." | `script_04_department_procurement.txt:37-38`, PAVAN: "…quoted one point one two lakhs in December is now ninety five thousand." | **FLAG:** "1.12 lakhs" is not literally in the cited line, which says "1.12 locks". The answer normalised the ASR spelling | |
| 8 | 004 | 95,000 | (same line as 7) | `meeting_004#u021`, Pavan, 01:05 | cue 22 (as row 7) | `script_04…:37-38` (as row 7) | | |
| 9 | 004 | 1.9 lakhs | Two machines come to 1.9 lakhs. | `meeting_004#u022`, Pavan, 01:10 | cue 23, 00:01:10,480: "Speaker 3: Two machines come to 1.9 **locks**." | `script_04…:39`, PAVAN: "Two machines come to one point nine lakhs." | **FLAG:** "1.9 lakhs" is not literally in the cited line ("1.9 locks"); ASR normalised by the answer | |
| 10 | 004 | 1.9 lakhs | The phase 2 purchase order is for 1.9 lakhs. | `meeting_004#u038`, Jayashree, 02:04 | cue 39, 00:02:04,060: "Speaker 1: Raise the phase **to** purchase order for 1.9 lakhs." | `script_04…:58-59`, JAYASHREE: "Pavan, raise the phase two purchase order for one point nine lakhs." | | |

## ASR spellings to know about

- **"locks" for lakhs:** 3 times, all in meeting_004 (the other four transcripts have none): cue 22 ("1.12 locks"), cue 23 ("1.9 locks"), and "We had planned 2.2 locks again" (not in the answer). The script has "lakhs" every time. This is why Gate 1 said keyword matching on `lakh` misses these lines.
- **"phase to" for "phase two"** (row 10): the answer says "phase 2". That's not an amount, but "phase 2" isn't literally in the cited line either. ASR also dropped the opening "Pavan," that the script has.
- Rows 3 to 6 keep the script's numbers as digits ("1.12 Lakhs", "4.5 lakhs"): the ASR wrote digits where the script spelled the words. "Lakhs" is capitalised in row 3, as in the transcript.

## What the answer leaves out

For context only; not a score.

- **meeting_003** is no match. Its script restates "Two point two lakhs approved for phase one" (`script_03_board_of_studies.txt:74`), as Gate 1 noted.
- **meeting_004's "planned 2.2 lakhs again"** (`script_04…:43`) is not in the answer. It's the nice-to-have that failed in all 4 runs of the 4/4 check, so the same as before.
