# Track A label self-check (test-retest, single annotator)

**Result: 9 of 10 judgements match the first pass**, measured before meeting_003:t013 was changed (see Outcome). Recomputed against today's `label_sheet.csv` it would read 10 of 10, because the first-pass label for t013 was replaced with the self-check one.

- The self-check covers 10 of the 30 sampled triples, relabelled blind by the same annotator who labelled `label_sheet.csv`.
- The blank sheet (`label_selfcheck.csv`) was drawn and committed before relabelling (`0bd98c3`, 2026-12-03). It was filled on 2026-12-04 without opening `label_sheet.csv`, then compared on judgement only.
- This measures how stable one annotator's labels are. It is not inter-annotator agreement.

## Draw

- `random.Random(7).sample(rows, k)` over the 30 rows of `label_sheet.csv`, k = 10. The first 10 ids of the k = 11 draw match the k = 10 draw.
- **meeting_004:t010 was replaced by meeting_005:t035** (the next draw, k = 11), because t010 was not blind:
  - its id is in `LABEL_RULES.md`, which records its re-judgement in the consistency review;
  - its triple is calibration example 4 in `label_calibration_examples.csv`, word for word.
- meeting_005:t035 appears in neither file.
- No other drawn id appears in either file, and t010 is the only one of the 30 sampled triples that matches a calibration example.

## Judgements

| triple | first pass | self-check | judgement | error_type (both wrong) |
|---|---|---|---|---|
| meeting_003:t011 | correct | correct | match | |
| meeting_002:t023 | correct | correct | match | |
| meeting_003:t031 | correct | correct | match | |
| meeting_004:t072 | correct | correct | match | |
| meeting_001:t020 | correct | correct | match | |
| meeting_001:t028 | wrong | wrong | match | match (wrong_relation) |
| meeting_002:t004 | correct | correct | match | |
| meeting_003:t013 | correct | wrong (wrong_relation) | **differs** | |
| meeting_004:t022 | correct | correct | match | |
| meeting_005:t035 | wrong | wrong | match | match (speaker_misattribution) |

**One row differs: meeting_003:t013** (Data mining, discussed, Association rules). The first pass judged it correct. The self-check judged it wrong (wrong_relation), with the note "course cannot discuss a topic; window says association rules are part_of data mining".

Both rows judged wrong in both passes got the same error_type.

## Outcome

The annotator adopted the self-check judgement for meeting_003:t013:
- it is now wrong (wrong_relation) in `label_sheet.csv`;
- it was posted as a new label, and the summary uses the latest label per annotator per triple;
- the entry is logged in `LABEL_RULES.md`.

Precision on the 30-triple sample went from 15/30 to 14/30.
