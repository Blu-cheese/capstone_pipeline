"""
RQ1 breakdown for any teacher (FINAL_PACKET_SPEC §2.2 item 1), with the
definitions of continual/rq3_diagnostics.row_accounting, which produced
Flash-Lite's numbers (results/diagnostics/row_accounting.json). For Flash-Lite
this function reproduces that file's counts exactly (tests/test_final_packet.py).

All counts are over the 2,018 frozen feature rows. A teacher's label is a
relation name or None (no label: abstention after 3 failed attempts, or a pair
missing from its answer). "In 17" = one of the 17 kept classes.

  agreement           teacher == gold (single gold label); None never agrees
  both / I            gold and teacher both in 17
  teacher track       teacher in 17, split into: correct (both, agree), wrong in
                      space (both, disagree), gold unanswerable, gold outside the
                      17 otherwise
  lost rows           gold in 17, teacher not: by the teacher's label
  count ratio         per class c of the 17: (rows the teacher labels c) / (rows
                      gold labels c), over all 2,018 rows (PREREG line 18, the
                      measure RQ1 used for Flash-Lite)
"""

from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np

UNANSWERABLE = "unanswerable"
NO_LABEL = "(no label)"


def breakdown(teacher: Sequence[Optional[str]], gold: Sequence[str],
              names: List[str]) -> Dict:
    t = np.array([NO_LABEL if v is None else v for v in teacher], dtype=object)
    g = np.array(list(gold), dtype=object)
    assert len(t) == len(g)
    t_in, g_in = np.isin(t, names), np.isin(g, names)
    agree = t == g
    both = t_in & g_in
    eps = 1.0 - float(agree[both].mean())

    tc, gc = Counter(t.tolist()), Counter(g.tolist())
    ratio = {c: tc.get(c, 0) / gc[c] for c in names}
    top3 = sorted(names, key=lambda c: (-ratio[c], c))[:3]
    lost = Counter(t[g_in & ~t_in].tolist())
    t_unans = t == UNANSWERABLE
    g_unans = g == UNANSWERABLE

    return {
        "rows": int(len(t)),
        "labelled_rows": int((t != NO_LABEL).sum()),
        "label_space": {"gold_in_17": int(g_in.sum()), "teacher_in_17": int(t_in.sum()),
                        "both": int(both.sum()), "gold_only": int((g_in & ~t_in).sum()),
                        "teacher_only": int((t_in & ~g_in).sum()),
                        "neither": int((~g_in & ~t_in).sum())},
        "agreement": {"all_rows": round(float(agree.mean()), 6),
                      "on_both": round(float(agree[both].mean()), 6),
                      "agree_on_both": int(agree[both].sum())},
        "I": {"size": int(both.sum()), "epsilon": round(eps, 6),
              "errors": int((both & ~agree).sum())},
        "teacher_track": {
            "rows": int(t_in.sum()),
            "correct": int((both & agree).sum()),
            "wrong_in_space": int((both & ~agree).sum()),
            "gold_unanswerable": int((t_in & g_unans).sum()),
            "gold_outside_17_other": int((t_in & ~g_in & ~g_unans).sum())},
        "lost_gold_rows": {
            "n": int((g_in & ~t_in).sum()),
            "by_teacher_label": dict(sorted(lost.items(), key=lambda kv: (-kv[1], kv[0])))},
        "unanswerable": {
            "gold_unanswerable_rows": int(g_unans.sum()),
            "teacher_unanswerable_answers": int(t_unans.sum()),
            "teacher_unanswerable_gold_unanswerable": int((t_unans & g_unans).sum()),
            "teacher_unanswerable_gold_in_17": int((t_unans & g_in).sum()),
            "teacher_unanswerable_gold_outside_17_other": int((t_unans & ~g_in & ~g_unans).sum()),
            "gold_unanswerable_teacher_in_17": int((g_unans & t_in).sum())},
        "count_ratio": {c: {"teacher": int(tc.get(c, 0)), "gold": int(gc[c]),
                            "ratio": round(ratio[c], 6)} for c in names},
        "top3_over_predicted": top3,
        "max_ratio_class": top3[0],
        "outside_17_teacher_counts": {k: int(v) for k, v in sorted(tc.items(), key=lambda kv: (-kv[1], kv[0]))
                                      if k not in names},
    }
