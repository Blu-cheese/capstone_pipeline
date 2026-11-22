# Pre-registration

Predictions are committed before the runs they predict. `git log -- PREREG.md`
is the record of when each line was written. A design change made after seeing a
number goes here as a declared ablation first; the primary result stays as is.

## Phase 6/7 predictions (line 0 written 2026-10-06, before the seed 1 and 2 joint baselines; lines 1 to 6 written 2026-10-08, before any replay/FKD run)

0. Joint baselines, seeds 1 and 2: the teacher/gold macro-F1 ratio stays within
   0.05 of seed 1234's 0.69 on both seeds.

Threshold: a difference counts as real only if it exceeds 0.03 (Phase 5 noise floor
on the final diagonal was ~0.03; joint baselines moved 0.034 across seeds from
initialisation alone) on at least 2 of 3 seeds.

Metric (clarified 2026-10-08, before any replay/FKD run): "final ACC" in predictions 1 to 3 means ACC_f1, and BWT means BWT_f1 (both from the macro-F1 R matrix); ACC_acc and BWT_acc are reported alongside as secondary.

1. Replay beats naive on final ACC in all 6 track x seed runs. (True by construction,
   since naive old-task rows are at zero. Recorded for completeness, not a finding.)
2. Gold track, FKD minus replay, final ACC: within ±0.03 on every seed (no real difference).
3. Teacher track, FKD minus replay, final ACC: within ±0.03 on every seed (no real difference).
4. Analogous pairs: FKD's drop on the cross-task pairs is smaller than replay's by more
   than 0.10 per-class F1 on at most 1 of 3 seeds, in the gold and teacher tracks.
5. The FKD minus replay gap is the same in the teacher track as the gold track (both
   within the threshold), because FKD acts at only two task boundaries. If a gap does
   appear, it is smaller in the teacher track, because the focal weight is computed
   from the noisy training label, so FKD concentrates on mislabeled memory samples.
6. Teacher track: the share of predictions going to the broad class falls in the tasks
   after the one where it is learned, under replay, because memory caps it at
   m = 10 samples like every other class.

### Lines 7 to 9 (written 2026-10-09, after Gate 2 and the seed-1234 primary runs, before any fixed-schedule run)

7. Fixed 10-epoch replay stage: FKD minus replay, final ACC_f1, is within ±0.03 on
   at least 2 of 3 seeds in both tracks, because s is near uniform (row entropy 98
   to 99% of max on seed 1234) and the FKD term is under 5% of the replay loss.
8. Fixed 10-epoch replay stage: plain KD forgets less than replay on the
   non-degenerate tasks (mean per-task forgetting, threshold 0.03, at least 2 of 3
   seeds) in both tracks, because it distils over OLD at full strength, where FKD's
   weighting shrinks the same term to a few percent of the loss.
9. Reporting: forgetting conclusions come from per-task forgetting on the
   non-degenerate tasks. BWT_f1 is reported but not read as forgetting when the
   degenerate task isn't last.

## RQ3 predictions (written 2026-11-05, after Gate 2, before any §2.4 run)

Disclosure: during Gate 2 smoke testing, Claude Code printed final macro-F1 for six
seed-1234 RQ3 runs (deleted, not part of the sweep). I have not seen those values.
These predictions were written with knowledge of the Gate 1 diagnostics (row
accounting, the confusion matrix C and its diagonal check, full-track broad-class
shares and Δ_replay) and the T7 label statistics. No RQ3 training result was used.

Threshold unchanged: real = |Δ| > 0.03 with the same sign across replicates,
on at least 2 of 3 seeds. Comparisons on final 17-class test macro-F1 unless stated.
Line 10 is scored on replicate 0.

10. Size. gold_I joint is about 0.06 below full gold joint (real): fewer rows and
    4 classes under 15, partly offset by I holding the rows the teacher handled,
    which are likely easier. gold_sub is about 0.09 below full gold: same size, no
    selection toward easy rows, and 6 to 7 thin classes. The matched-row ratio
    teacher_I / gold_I is about 0.78, above 0.68 to 0.71, because part of the
    unmatched gap was data size and the 169 out-of-space rows.

11. Rate vs structure, joint: teacher_I is lower than rand_I. Uniform flips leave
    the correct label as the local majority in every class region. The teacher has
    three classes where the wrong label is the majority (children and parents to
    other_family, positive_impression to girl/boyfriend), plus errors clustered on
    similar examples. Both change which class wins.

12. Instance dependence, joint: teacher_I is the same as perm_I. In the 14 diagonal-
    dominant classes, the teacher's clustered errors should hurt more than perm_I's
    scattered ones. In the 3 non-dominant classes the reverse is likely: perm_I
    spreads the wrong majority across the whole class region, while the teacher's
    correct rows stay clustered. Over 17 classes I expect these to roughly cancel.

13. Δ_replay is not real-positive for teacher_I, perm_I, rand_I or gold_I. So the
    controls' clauses hold and the structured conditions' clauses don't: "partly:
    gold_I, rand_I", which means no support for the core claim. Basis: full teacher
    track Δ_replay was -0.014 / +0.022 / -0.083, and joint is the usual upper bound
    under clean labels.

14. Balancing (macro-F1): Δ_bal recovers at least 50% of Δ_replay. Expected to
    fail by rule, since 13 predicts no real replay gain.

15. Broad-class share under joint: teacher_I and perm_I exceed 2x the gold test
    share (4.8%); rand_I does not. Replay reduces the share in teacher_I and
    perm_I by more than 3 points.

16. Reporting: replicates ran (r = 0, 1, 2). A cell is real only if the threshold
    holds and the sign agrees across replicates.

17. Balancing (share): in teacher_I, joint_balanced recovers at least 60% of
    replay's broad-class share reduction, on at least 2 of 3 seeds. Both bring
    other_family to about 1/17 of the effective training mass, so most of
    replay's effect on the share should be class balancing.

rq3-scoring:
  line10_gold_I_minus_gold   = -0.06
  line10_gold_I_real         = yes
  line10_gold_sub_minus_gold = -0.09
  line10_ratio               = 0.78
  line11                     = lower
  line12                     = same
  line13                     = partly: gold_I, rand_I
  line13_controls            = not_real_positive
  line14_pct                 = 50
  line14_expect              = fails
  line15_pp                  = 3
  line15_expect              = holds
  line17_pct                 = 60
  line17_expect              = holds

## Final packet, part A: teachers (written 2026-11-18, after Gate 1, before relabelling)

Written after the 10-dialogue smoke tests (dialogues 0 to 9). On those pairs,
gold agreement was 63% for gemini-3.8-flash (thinking level low), 45% for
Flash-Lite and 23% for gpt-oss-20b (reasoning effort low). These predictions
are informed by that. gemini-3.8-flash is the primary extra teacher; gpt-oss
predictions go in part A2, committed before its relabel.

Definitions: computed on the 2,018 frozen feature rows. "Both-in-17" means gold
and teacher are both single-label and inside the 17 classes. For line 18, the
count ratio of class c = (rows the teacher labels c) / (rows gold labels c),
counted over all 2,018 rows, the same measure RQ1 used for Flash-Lite
(per:other_family 144 / 26 = 5.5). Only the 17 classes are scored; classes
outside them (e.g. per:acquaintance) are reported but don't count. A dialogue
left unlabelled after 3 attempts counts as an abstention.

18. Collapse: (a) gemini-3.8-flash has at least one of the 17 classes with a
    count ratio of at least 3.0. (b) The class with its highest ratio among the
    17 is per:other_family. Parts (a) and (b) are scored separately.

19. Error rate on the both-in-17 rows: gemini-3.8-flash between 0.20 and 0.35
    (Flash-Lite: 0.397), so lower than Flash-Lite.

20. Rowset size: |I_flash| between 800 and 1,100 (Flash-Lite: 710; upper limit
    1,327, the gold rows in the 17).

## Final packet, part B: runs (written 2026-11-20, before the Gate 2 sweep)

Written after Gate 2, which reported part A's outcome (18 to 20 all failed:
gemini-3.8-flash's top count ratio is per:friends at 1.63, error rate 0.161 on
1,122 both-in-17 rows) and the condition statistics. No sweep run had been made.

Threshold unchanged: real only if it exceeds 0.03 on at least 2 of 3 task
orders, with the replicate range not crossing zero (line 16). Final 17-class
test macro-F1, joint, unless stated. Differences are paired by replicate.

21. Tolerance, joint: tmix_n minus umix_n is not real at every n in
    {71, 142, 213}.

22. Tolerance shape, joint, on the umix curve: macro-F1 stays flat until
    n = 142 then falls. [flat_until n: gold_I minus the curve not real-positive
    below n, real at n and above.] The student loses less than 0.05 macro-F1
    against gold_I up to a rate of 0.10.

23. Broad-class share, joint: tmix_n's test share of per:other_family exceeds
    2x the gold test share from n = 142; umix_n never does. [exceeds = every
    replicate on 2 of 3 seeds; "from n" = not below n, yes at n and above;
    n = 282 is teacher_I / rand_I.]

24. Extra teacher, joint: teacher_I_flash minus rand_I_flash is not real.

25. Correction, joint: fc_S does not beat relabel_S; fc_S_relabel does not
    beat relabel_S [beats = real-positive]; fc_oracle recovers at least 40% of
    the gold_I minus teacher_I gap [every replicate, 2 of 3 seeds with a real
    gap].

26. Worst case, joint: single_near is lower than teacher_I by more than 0.08;
    single_rand is lower by more than 0.03 [every replicate, 2 of 3 seeds].
    joint_balanced recovers at least 20% of single_near's loss, where the loss
    is gold_I minus single_near under joint.

27. Equivalence (part B, n = 10 draws, each the mean of its 5 inits),
    teacher_I vs rand_I, joint: within δ = 0.03 (primary) inconclusive;
    within δ = 0.05 (secondary) equivalent. One-sided 95% bound in [5]'s
    direction: teacher noise costs at most 0.01 macro-F1 more than uniform
    noise. MDE comes out at about 0.02, within ± 0.01.

28. Reporting: every "not real" in the paper is stated with its MDE or its TOST
    result, never as "no difference" alone.

29. Same rows, two teachers, joint: on the 633 rows in both I and I_flash,
    flash_common scores higher than flashlite_common.

final-scoring:
  line21              = not_real
  line22_curve        = umix
  line22_shape        = flat_until 142
  line22_tol_rate     = 0.10
  line23_tmix_from    = 142
  line23_umix         = never
  line24              = not_real
  line25_fc_S         = does_not
  line25_fc_S_relabel = does_not
  line25_oracle_pct   = 40
  line26_near_gap     = 0.08
  line26_rand_gap     = 0.03
  line26_bal_pct      = 20
  line27_d03          = inconclusive
  line27_d05          = equivalent
  line27_bound        = 0.01
  line27_mde          = 0.02
  line27_mde_tol      = 0.01
  line29              = higher