# Track A triple labelling rules

Annotator: Adithya Shetty (single annotator). Labelled 2026-12-02.

## History
- These rules and the calibration examples (label_calibration_examples.csv) were written
  on 2026-12-02 before any of the 30 sampled triples were labelled. This file was only
  committed after labelling, so git does not show that order.
- After the first pass, an LLM-assisted consistency review flagged rows that might not
  match these rules. The annotator made every judgement. Two rows changed:
  - meeting_004:t010: correct -> wrong (wrong_relation). The window describes money
    already spent, not a budget; the rule for this was already written (see
    wrong_relation). Precision went from 16/30 to 15/30.
  - meeting_005:t055: resolution_miss -> speaker_misattribution, under the tie-break
    rule below, which was added after labelling. Precision unchanged.
- After the blind self-check of 10 rows (selfcheck_result.md, 2026-12-04), one row
  changed: meeting_003:t013: correct -> wrong (wrong_relation), adopting the
  self-check judgement. Precision went from 15/30 to 14/30.

## Convention
The extraction prompt lists the 20 relation names with no definitions or direction.
A triple must read correctly as the sentence "subject relation object".
- teaches: person -> course
- heads, member_of: person -> department / committee / project
- assigned_to: the person who has to do it -> the task
- proposed, approved, rejected, postponed, decided_on: person or committee -> the thing
- deadline_for: deadline -> task or project
- scheduled_for: event or task -> date or deadline
- budget_for: amount -> item ("2.2 lakhs is the budget for X")
- reports_to: person -> their manager
- supervises: supervisor -> person or project
- enrolled_in: person -> course
- depends_on: thing -> what it needs
- blocked_by: thing -> what blocks it
- part_of: part -> whole
- replaced_by: old -> new
- discussed: either direction

## Entity types
The schema has 10 types (PERSON, COURSE, DEPARTMENT, COMMITTEE, PROJECT, RESOURCE,
EVENT, DEADLINE, POLICY, TOPIC) and no type for money, tasks or dates. Money as
RESOURCE or TOPIC, tasks as PROJECT, TOPIC or EVENT, and dates as DEADLINE or EVENT
are fine.

## Judgements
- correct: subject, relation, object and direction all right. error_type blank.
- wrong: pick the ONE main error:
  - speaker_misattribution: wrong person per true_speaker, unless named in the line
  - direction_inverted: ONLY if swapping subject and object would make it correct
  - overloaded_relation: discussed (or budget_for) used where the window has a
    decision, assignment, proposal, schedule, dependency or ownership. ONLY if
    swapping in the specific relation would make it correct
  - wrong_entity_type: ONLY if fixing the type alone would make it correct, and only
    when clearly wrong (a person not typed PERSON, money typed PERSON)
  - wrong_relation: the relation doesn't hold at all (never discussed together; the
    person gave the task rather than received it; a quoted price or cost with no
    money set aside, labelled budget_for)
  - number_as_entity: a bare number stands in for a person or thing (money is fine)
  - resolution_miss: a name variant not merged with its existing node, or a pronoun
    left unresolved when the window makes it clear
  - placeholder_leakage, self_loop: as named
- unsure: only when the window doesn't settle it. error_type blank.

## Tie-break (added after labelling, 2026-12-02)
When a row has two errors, record the one that happens earliest in the pipeline
(speaker naming before resolution before extraction).

## Reporting
- Strict precision counts every wrong row.
- Facts-only precision also counts direction_inverted, overloaded_relation and
  wrong_entity_type rows as correct (right fact, wrong form).
