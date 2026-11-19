# Final packet Gate 2 report (FINAL_PACKET_SPEC §5)

November 19, 2026. No sweep run has been made. The only training runs are the 6
T19 reproductions, which all matched exactly. Every final-packet plan refuses
until PREREG part B is committed (tested through the real CLI). §2.5 Part A
statistics on the RQ3 runs have not been computed or shown: make_tables holds
them back until part B is at HEAD.

| what | commit |
|---|---|
| PREREG part A (lines 18 to 20, Flash only) | `a5039ac` |
| Flash relabel: run summary, cache manifest, backup record | `90eead8` |
| Last-pair check | `a832113` |
| Gate 2 code and tests | `4c3f43f` |
| Frozen conditions, Flash row labels, T13, PREREG 18-20 tables | `60b1b02` |
| T19 reproduction runs and table | `eb4d1d2` |
| PREREG part B | **not yet: Adithya** |

## Verdict first

- **PREREG part A failed on every part.** gemini-3.8-flash doesn't collapse into a
  broad class. Its error rate is lower than predicted and its rowset is larger
  than predicted.
- **Flash's main way of losing rows is abstaining, not collapsing.** It answers
  `unanswerable` 545 times, and 378 of those are correct abstentions. It drops
  205 gold-in-17 rows, against Flash-Lite's 617. Of those 205, 126 are
  `unanswerable` and 68 are `per:dates`; 53 of the 68 are gold `girl/boyfriend`
  rows (DialogRE's `dates` is the romantic sense, a near-synonym outside the 17).
- Everything else Gate 2 needs is built and tested: 477 checks across 7 suites,
  all passing.
- The common-rows comparison was trivial to add, so it's in (633 rows,
  `flashlite_common` / `flash_common` / `gold_common`, joint and
  joint_balanced, 54 runs).
- The PREREG part B template is at the end of this report, ready to fill.

## 1. PREREG part A, scored as committed

Thresholds are read from the committed text (`prereg_final.parse_part_a`). It
refuses if the wording at HEAD changes. Bounds are inclusive. Over the 2,018
frozen feature rows.

| line | prediction | outcome | verdict |
|---|---|---|---|
| 18(a) | some class of the 17 with count ratio ≥ 3.0 | highest is per:friends, 1.629 | **FAILED** |
| 18(b) | highest-ratio class is per:other_family | per:friends (other_family 1.077) | **FAILED** |
| 19 | error rate on both-in-17 rows in [0.20, 0.35] | 0.1613 (181 of 1,122) | **FAILED** |
| 20 | I_flash size in [800, 1,100] | 1,122 | **FAILED** |

Line 19 fails low: Flash is better than the range predicted, so "lower than
Flash-Lite" is true, but the line as written is the range. Line 20 misses by 22
rows.

Count ratios for the 17 classes (rows the teacher labels c / rows gold labels c,
all 2,018 rows):

| class | gold | Flash-Lite rows (ratio) | Flash rows (ratio) |
|---|---|---|---|
| org:employees_or_members | 18 | 20 (1.11) | 16 (0.89) |
| per:age | 16 | 15 (0.94) | 13 (0.81) |
| per:alternate_names | 444 | 196 (0.44) | 397 (0.89) |
| per:children | 58 | 23 (0.40) | 64 (1.10) |
| per:employee_or_member_of | 18 | 23 (1.28) | 17 (0.94) |
| per:friends | 97 | 50 (0.52) | **158 (1.63)** |
| per:girl/boyfriend | 156 | 103 (0.66) | 65 (0.42) |
| per:negative_impression | 55 | 56 (1.02) | 50 (0.91) |
| per:other_family | 26 | **144 (5.54)** | 28 (1.08) |
| per:parents | 64 | 27 (0.42) | 72 (1.12) |
| per:pet | 15 | 16 (1.07) | 14 (0.93) |
| per:positive_impression | 123 | 45 (0.37) | 65 (0.53) |
| per:roommate | 50 | 21 (0.42) | 50 (1.00) |
| per:spouse | 67 | 26 (0.39) | 94 (1.40) |
| per:title | 81 | 73 (0.90) | 95 (1.17) |
| per:visited_place | 22 | 15 (0.68) | 24 (1.09) |
| per:works | 17 | 26 (1.53) | 9 (0.53) |

Flash-Lite's top 3: other_family 5.54, works 1.53, employee_or_member_of 1.28.
Flash's top 3: friends 1.63, spouse 1.40, title 1.17. Outside the 17, Flash never
uses per:acquaintance (Flash-Lite: 442).

**The 23 rows Flash-Lite never labelled** are out of scoring and out of I_flash
(they have no features). Flash labelled all 23, and 13 agree with gold. Its
labels there: unanswerable 10, alternate_names 2, friends 2, spouse 2, dates 2,
one each of parents, positive_impression, subordinate, children and title.

## 2. RQ1 breakdown, Flash next to Flash-Lite

Same definitions and code path as Flash-Lite's `row_accounting.json`
(`continual/rq1.py`). A test checks that Flash-Lite's column reproduces that
file exactly. Table T13 in `results/tables/T13_teachers.md`.

| measure | Flash-Lite | Flash |
|---|---|---|
| agreement, all 2,018 rows | 37.4% | 71.8% |
| agreement, both-in-17 rows | 60.3% | 83.9% |
| I_T size / error rate | 710 / 0.397 (282) | 1,122 / 0.161 (181) |
| teacher track (teacher in 17) | 879 | 1,231 |
| ... correct | 428 | 941 |
| ... wrong in space | 282 | 181 |
| ... asserted where gold is unanswerable | 125 | 85 |
| ... gold outside the 17, other | 44 | 24 |
| gold-in-17 rows lost | 617 | 205 |

**Unanswerable.** Gold has 471 unanswerable rows of the 2,018.

| teacher answered unanswerable | Flash-Lite | Flash |
|---|---|---|
| total | 606 | 545 |
| gold unanswerable (correct abstention) | 277 | 378 |
| gold in the 17 (lost row) | 274 | 126 |
| gold outside the 17, other | 55 | 41 |

(The labeller's printout said 555 for Flash; that was over its 2,041 rows. The
other 10 are among the 23 pairs above.)

**Gold-in-17 rows each teacher drops, and why.** A row drops when the teacher's
label is outside the 17.
- Flash-Lite drops 617:
  - per:acquaintance 319, mostly gold alternate_names 110, girl/boyfriend 48,
    friends 46 and positive_impression 43
  - unanswerable 274, mostly gold alternate_names 112, positive_impression 29,
    girl/boyfriend 29 and title 22
  - dates 7, origin 4, and 13 others
- Flash drops 205:
  - unanswerable 126, mostly gold alternate_names 47, positive_impression 30
    and girl/boyfriend 21
  - per:dates 68: gold girl/boyfriend 53, positive_impression 14, friends 1
  - client 4, boss 2, place_of_work 2, siblings 2, alumni 1

So Flash-Lite loses rows to a broad class (acquaintance) and to abstention,
while Flash loses them mainly to abstention and to a near-synonym that sits
outside the 17. The 17-class space was built from Flash-Lite's counts. That
favours Flash-Lite, but it also costs Flash those 68 `dates` rows.

## 3. What's built (§2.1 to §2.4, Part B, common rows)

All tracks come from `continual/conditions.py` and are frozen to
`results/conditions/` (120 files plus 20 Part B files). A run refuses unless its
labels, and for fc tracks its correction matrices, equal the committed file.

| plan | tracks | regimes | runs |
|---|---|---|---|
| `tolerance` (§2.1) | tmix_71/142/213, umix_71/142/213, umix_355 | joint, joint_balanced, replay | 189 |
| `flash` (§2.2) | gold_I_flash, teacher_I_flash, perm_I_flash, rand_I_flash | joint, joint_balanced, replay | 108 |
| `common` (new) | flashlite_common, flash_common, gold_common | joint, joint_balanced | 54 |
| `correction` (§2.3) | relabel_S, fc_S, fc_S_relabel, fc_oracle | joint, joint_balanced | 72 |
| `worstcase` (§2.4) | single_rand, single_near | joint, joint_balanced, replay | 54 |
| `partb` (§2.5 Part B) | teacher_I, perm_I, rand_I, draws 1001 to 1010 × 5 inits | joint, joint_balanced | 300 |
| `t19` (§2.8) | gold, teacher joint baselines | joint | 6, done |

That's 777 sweep runs, plus 108 for gpt-oss if it runs. Endpoints (gold_I,
teacher_I, rand_I, perm_I) come from the RQ3 runs at `504fb3e`.

**Choices fixed at Gate 2.** The spec left these open; please confirm or
change them before part B.

1. `single_rand` draws its 282 rows with `default_rng((d, 4))`, d = s + 100r: a
   tuple stream, like tmix/umix, so it's distinct from rand_I's integer stream.
   Gate 1's cap check used `default_rng(d)`; with no cap, that doesn't matter.
2. The S sample (§2.3) is drawn once per task order (`default_rng(s + 7)`) and
   shared across replicates, so replicates vary only the init. fc_oracle has no
   draw.
3. `perm_I_flash` and `rand_I_flash` use draw seeds d = s + 100r, the same seeds
   as RQ3. A test shows the helper reproduces RQ3's saved perm_I and rand_I
   exactly, so they're "built exactly as in RQ3".
4. **Forward correction:** loss = NLL of logsumexp_g(log_softmax(z)_g + log
   T[g, t]), i.e. log(softmax(z)·T). With T = I, joint and joint_balanced
   reproduce the uncorrected runs bit for bit (tested on weights).
5. **Part B identity:** seed field 1234 (split 1234's class index), replicate
   label `d{d}i{init}`, explicit init always (a test refuses an init outside the
   spec table).
6. **T19:** group (a) is derived by rule (dropped, ≥ 15 gold train rows), and it
   equals the review's four. The dropped test rows match Gate 1 (125 / 152 /
   388).

**Condition stats** (`results/tables/final_condition_stats.md`) cover every new
track × task order × replicate plus the 20 Part B draws, with all 17 class
counts, other_family and Flash's own broad class (per:friends). **No class is at
zero anywhere.** The tightest spots:

| condition | rows | changed vs gold | smallest classes |
|---|---|---|---|
| tmix_n / umix_n | 710 | exactly n | visited_place 9 to 11 (19 under umix_355) |
| *_I_flash | 1,122 | 0 / 181 / 181 / 181 | works 12 (gold), 9 (Flash) |
| relabel_S, fc_S_relabel | 710 | 251 to 262 | visited_place 10 |
| fc_S T̂ | | | identity rows (gold class absent from S): 4 / 2 / 1 for seeds 1234 / 1 / 2 |
| single_rand | 710 | 282, all to other_family (298 rows) | visited_place 2 (s1234 r1), works 3 |
| single_near | 710 | 282 (no draw) | pet 8, roommate 8 |
| common rows | 633 | Flash-Lite 244, Flash 112 vs gold | works 2 under flash_common, 5 under gold |
| Part B perm_I / rand_I | 710 | 282 | visited_place 10 / works 16 |

- perm_I_flash's confusion matrix equals teacher_I_flash's, and Part B perm_I's
  equals teacher_I's. Both are asserted on every draw.
- single_rand gets close to emptying a class: visited_place drops to 2 rows in
  one draw. That's the uncapped design you chose at Gate 1; flagging it because
  it's tighter than single_near.

## 4. §2.5 Part A: held back

Not computed and not shown. `make_tables.table_T18_partA` prints "held back
until PREREG part B is committed" and returns. The code is written and its
statistics functions are tested on toy literals only (test 8).

## 5. T19 (§2.8)

The 6 reproduction runs (`run_all --plan t19` at `60b1b02`) each match the
saved baseline's per-class F1 (stored at 4 decimals), test macro-F1 and accuracy
at full precision, best epoch and epochs run. The bounds are in
`results/tables/T19_label_space_bounds.md`, 36 rows: 3 scopes × 2 tracks × 3 seeds
× (joint, replay final row). For example, gold joint on seed 1234:

| scope | accuracy | macro-F1 range |
|---|---|---|
| 17 classes | 0.580 | 0.451 |
| + (a) | 0.523 | 0.141 to 0.365 |
| + (a) + (b) | 0.467 | 0.059 to 0.226 |
| + unanswerable | 0.367 | 0.034 to 0.219 |

The lower macro-F1 bound is very loose because it lets any single kept class
absorb every dropped row.

## 6. Tests

| suite | result |
|---|---|
| tests/test_final_packet.py (new) | 102 passed, 0 failed |
| tests/test_conditions.py | 116 passed, 0 failed |
| tests/test_fkd.py | 59 passed, 0 failed, 0 skipped |
| tests/test_harness.py | 16 passed, 0 failed |
| tests/test_parsers.py | 38 passed, 0 failed |
| tests/test_pipeline_fixes.py | 87 passed, 0 failed |
| tests/test_labeller.py | 59 passed, 0 failed |

`test_final_packet` covers spec tests 1 to 10 with the amendments:
1. RQ3 vectors bit-identical; umix_282 = rand_I and tmix_282 = teacher_I per
   (s, r); one RQ3 cell per regime rerun identical; Phase 7 + RQ3 tables
   byte-identical with final runs present
2. mixing counts
3. nesting per (s, r)
4. caches, reasoning setting, the Flash row vector = the cache
5. forward correction, including the bit-for-bit T = I runs
6. single target against a brute-force cosine sort
7. determinism and the seed-collision check
8. TOST, bound and MDE on hand-computed literals
9. the run guard through the CLI, the parsers and part A's text check
10. T19 bounds on a toy confusion matrix

Plus:
- Flash-Lite's RQ1 reproduces `row_accounting.json`
- PREREG 21 to 29 scoring on a synthetic grid (each line holds where built to,
  and fails when its prediction is flipped)
- Part B and fc run dirs
- the T19 reruns

The reruns in tests 1 and 5 train in temp dirs and compare against saved values
or each other; they print pass/fail only. `test_conditions` test 9 now also
excludes the new table names from its Phase 7 file set; the Phase 7 files
themselves are byte-identical.

## 7. PREREG part B template

Not put in PREREG.md. Copy it in, fill the blanks, and commit. The guard needs
the heading's date and every `____` filled, and the `final-scoring:` block must
match your prose. Definitions are fixed in `make_tables.py` (final packet
section) and summarised in brackets.

```
## Final packet, part B: runs (written YYYY-MM-DD, before the Gate 2 sweep)

Written after Gate 2, which reported part A's outcome (18 to 20 all failed:
gemini-3.8-flash's top count ratio is per:friends at 1.63, error rate 0.161 on
1,122 both-in-17 rows) and the condition statistics. No sweep run had been made.

Threshold unchanged: real only if it exceeds 0.03 on at least 2 of 3 task
orders, with the replicate range not crossing zero (line 16). Final 17-class
test macro-F1, joint, unless stated. Differences are paired by replicate.

21. Tolerance, joint: tmix_n minus umix_n is not real at every n in
    {71, 142, 213} / is real from n = ____ upward, with tmix ____ (higher or
    lower) than umix.

22. Tolerance shape, joint, on the ____ curve (umix or tmix): macro-F1 falls
    roughly linearly / stays flat until n = ____ then falls / stays flat.
    [flat_until n: gold_I minus the curve not real-positive below n, real at n
    and above; linear: real from 71 and the drop increasing at every level on
    2 of 3 seeds.] The student loses less than 0.05 macro-F1 against gold_I up
    to a rate of ____ (one of 0.10, 0.20, 0.30, 0.397, and 0.50 for umix).

23. Broad-class share, joint: tmix_n's test share of per:other_family exceeds
    2x the gold test share from n = ____ (or never); umix_n never does / does
    from n = ____. [exceeds = every replicate on 2 of 3 seeds; "from n" = not
    below n, yes at n and above; n = 282 is teacher_I / rand_I.]

24. Extra teacher, joint: teacher_I_flash minus rand_I_flash is not real /
    real-positive / real-negative.

25. Correction, joint: fc_S beats / does not beat relabel_S; fc_S_relabel
    beats / does not beat relabel_S [beats = real-positive]; fc_oracle recovers
    at least ____% of the gold_I minus teacher_I gap [every replicate, 2 of 3
    seeds with a real gap].

26. Worst case, joint: single_near is lower than teacher_I by more than ____;
    single_rand is lower by more than ____ [every replicate, 2 of 3 seeds].
    joint_balanced recovers at least ____% of single_near's loss, where the loss
    is gold_I minus single_near under joint.

27. Equivalence (part B, n = 10 draws, each the mean of its 5 inits),
    teacher_I vs rand_I, joint: within δ = 0.03 (primary) equivalent /
    not equivalent / inconclusive; within δ = 0.05 (secondary) equivalent /
    not equivalent / inconclusive. One-sided 95% bound in [5]'s direction:
    teacher noise costs at most ____ macro-F1 more than uniform noise. MDE
    comes out at about ____, within ± ____.

28. Reporting: every "not real" in the paper is stated with its MDE or its TOST
    result, never as "no difference" alone.

29. Same rows, two teachers, joint: on the 633 rows in both I and I_flash,
    flash_common scores higher than / the same as / lower than
    flashlite_common [the same = not real].

final-scoring:
  line21              = ____
  line22_curve        = ____
  line22_shape        = ____
  line22_tol_rate     = ____
  line23_tmix_from    = ____
  line23_umix         = ____
  line24              = ____
  line25_fc_S         = ____
  line25_fc_S_relabel = ____
  line25_oracle_pct   = ____
  line26_near_gap     = ____
  line26_rand_gap     = ____
  line26_bal_pct      = ____
  line27_d03          = ____
  line27_d05          = ____
  line27_bound        = ____
  line27_mde          = ____
  line27_mde_tol      = ____
  line29              = ____

Framing map:
- 21 and 24 hold: "same rate, same cost" generalises across rates and
  teachers; keep the title.
- 21 fails: the headline becomes "the cost depends on the rate"; report the
  crossover point.
- 24 fails: the result is teacher-specific; give the error rates and collapse
  class side by side.
- Correction (fc_S or fc_S_relabel) beats relabel_S: the paper's positive
  result, in the abstract. Neither does: the practical recipe stays "balance
  the classes"; report the correction as a negative result.
- 27 equivalent within 0.03: claim equivalence within 0.03. Within 0.05 only:
  claim that, and say it doesn't rule out gaps of 3 to 5 points. Inconclusive
  at both: keep the resolution wording. In every branch, give the one-sided
  bound.
- Flash abstains rather than collapses: if teacher_I_flash's joint student
  shows no broad-class over-prediction (test share of per:other_family and of
  Flash's own top-ratio class per:friends both at most 2x the gold share,
  every replicate, 2 of 3 seeds), the "different shape" claim is
  Flash-Lite-specific: say Flash-Lite collapses and Flash abstains. If it does
  over-predict, the collapse shape isn't specific to Flash-Lite.
- 29: higher means label quality on shared rows separates the teachers; the
  same means the gap comes from which rows each teacher keeps, not from its
  labels there.
```

Allowed values in the block:

| key | allowed |
|---|---|
| line21 | `not_real` or `real_from <n> higher` / `real_from <n> lower` (n = 71, 142, 213) |
| line22_curve | `umix` or `tmix` |
| line22_shape | `linear`, `flat` or `flat_until <n>` (n on that curve: 71, 142, 213, 282, plus 355 for umix) |
| line22_tol_rate | `0`, `0.10`, `0.20`, `0.30`, `0.397`, plus `0.50` for umix |
| line23_tmix_from | `never` or `<n>` |
| line23_umix | `never` or `from <n>` |
| line24 | `not_real`, `real_positive` or `real_negative` |
| line25_fc_S, line25_fc_S_relabel | `beats` or `does_not` |
| line29 | `higher`, `same` or `lower` |
| the rest | numbers: pct keys in percent, gaps / bound / MDE in macro-F1 |

**Part B2 (gpt-oss).** A separate section, committed only if gpt-oss runs:

```
## Final packet, part B2: gpt-oss (written YYYY-MM-DD)

24b. Extra teacher, joint: teacher_I_gptoss minus rand_I_gptoss is not real /
     real-positive / real-negative.

final-scoring-b2:
  line24b = ____
```

The gpt-oss tracks aren't built yet. After its relabel they're the Flash tracks
with `gptoss` in place of `flash` (one more `EXTRA_TEACHERS` entry and four
track names). Until B2 exists, line 24b reads "not scored".

## 8. After part B is committed

These run from one commit; commit all outputs once at the end. Adithya runs them:

```
caffeinate -i venv/bin/python -m continual.run_all --plan tolerance
caffeinate -i venv/bin/python -m continual.run_all --plan flash
caffeinate -i venv/bin/python -m continual.run_all --plan common
caffeinate -i venv/bin/python -m continual.run_all --plan correction
caffeinate -i venv/bin/python -m continual.run_all --plan worstcase
caffeinate -i venv/bin/python -m continual.run_all --plan partb
venv/bin/python -m continual.make_tables --only final
```

- make_tables accepts a different hash per part, but needs one hash within each
  part.
- §2.5 Part A (T18) builds automatically once part B is at HEAD.
- T14 to T17, F3 and F4 aren't written yet. They're presentation only: PREREG
  21 to 29 are scored by the code committed now. I'll write them before the
  sweep finishes, from saved files, without looking at results first.
