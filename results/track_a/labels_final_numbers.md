# Track A label numbers (final, 30-triple sample)

**Strict precision is 14/30 = 0.467** (Wilson 95% [0.302, 0.639]), from one annotator. One minus precision is the meeting-task noise rate on the frozen graph.

## Method

- **Source:** `results/track_a/triple_labels.jsonl` (sha256 `d5615186db9ca981f54baa42573ae07c9e7dedc8e9e72425b1da20e85274938e`, last changed in `0684bbf`).
- **Latest label per triple:** the file has 31 records, all in the sample, from 1 annotator (Adithya). The latest label per (annotator, triple) wins, which is the backend's `/labels/summary` rule, giving 30 labels for the 30 sampled triples.
- **Relations:** taken from `results/track_a/label_sample.json` (seed 20261125).
- **Wilson interval:** z = 1.96, the same formula as `app/backend/labels.py`.
- **Computed** 2026-12-04, by script, from the saved files. No label was changed.

## Precision

| | correct | of | precision | Wilson 95% |
|---|---|---|---|---|
| Strict | 14 | 30 | 0.467 | [0.302, 0.639] |
| Facts-only | 16 | 30 | 0.533 | [0.361, 0.698] |

- **Strict** counts every wrong row as wrong. There are no unsure rows, so the denominator is all 30.
- **Facts-only** uses the definition in `LABEL_RULES.md` (Reporting): `direction_inverted`, `overloaded_relation` and `wrong_entity_type` rows also count as correct ("right fact, wrong form").
  - The first two types have 0 rows, so today this equals counting only `wrong_entity_type` rows as correct (also 16/30).
  - The two definitions will differ if either type appears in a later label.

Strict precision matches the saved `labels_summary.json`.

## Error types (16 wrong rows)

| error_type | rows |
|---|---|
| wrong_relation | 8 |
| speaker_misattribution | 6 |
| wrong_entity_type | 2 |
| direction_inverted, overloaded_relation, number_as_entity, self_loop, placeholder_leakage, resolution_miss | 0 |

`speaker_misattribution` comes from the known speaker-naming swaps in meetings 003 and 005 (`GATE2_REPORT.md`). Those are a naming-step error, not an extraction error.

## Two relations

| relation | in sample | correct | wrong (by error_type) |
|---|---|---|---|
| discussed | 9 | 6 | speaker_misattribution 2, wrong_relation 1 |
| assigned_to | 5 | 1 | wrong_relation 3, speaker_misattribution 1 |

- **`discussed`** is 9 of 30 sampled triples (30%). The frozen graph's share is 31.3% (147/469).
- **`assigned_to`** has 3 `wrong_relation` rows, and in each the object is a person or committee rather than a task. Per the notes, the window shows someone notifying, discussing with or sending something to that person or group, not handing over a task. The convention in `LABEL_RULES.md` is assigned_to: person -> task.

The other sampled relations: proposed 7, deadline_for 2, postponed 2, and 1 each of rejected, part_of, budget_for, approved and scheduled_for.

## Caveats

- **One annotator.** No inter-annotator agreement exists.
- **Self-check:** 9 of 10 judgements matched the first pass in a blind relabel of 10 rows (`selfcheck_result.md`). The one disagreement, meeting_003:t013, was then changed to the self-check judgement, moving precision from 15/30 to 14/30.
- **Small sample:** n = 30, so the interval is wide, about ±0.17.
- **Synthetic meetings:** the five meetings are Edge-TTS synthetic college staff meetings, not AMI and not real recordings.
