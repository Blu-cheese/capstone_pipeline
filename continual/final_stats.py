"""
Resolution and equivalence statistics (FINAL_PACKET_SPEC §2.5, with the
pre-Gate 1 amendments). Pure functions; nothing here reads runs.

Input: one paired difference per unit of analysis (a task order for Part A,
n = 3; a draw for Part B, n = 10), each the mean over that unit's init seeds of
F(teacher_I) - F(X), X = rand_I or perm_I, paired by init.

  ci90        mean +/- t(0.95, n-1) * sd / sqrt(n), sd with ddof 1
  TOST at d   equivalent      the 90% CI lies inside (-d, +d)
              not_equivalent  the CI lies entirely outside [-d, +d]
              inconclusive    otherwise
              margins 0.03 (primary) and 0.05 (secondary)
  bound L     the lower end of the 90% CI = the one-sided 95% lower bound on
              teacher_I - X. The data rule out teacher noise costing more than
              max(0, -L) macro-F1 beyond X ([5]'s direction).
  MDE         (t(0.975, n-1) + t(0.80, n-1)) * sd / sqrt(n): the paired difference
              detectable with 80% power at two-sided alpha 0.05, from the
              observed sd of the per-unit differences
"""

import math
from typing import Dict, Sequence

import numpy as np
from scipy import stats

MARGINS = (0.03, 0.05)


def tost(lo: float, hi: float, delta: float) -> str:
    if -delta < lo and hi < delta:
        return "equivalent"
    if lo > delta or hi < -delta:
        return "not_equivalent"
    return "inconclusive"


def mde(sd: float, n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    return float((stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)) * sd / math.sqrt(n))


def resolution(diffs: Sequence[float], margins=MARGINS) -> Dict:
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.95, n - 1)) * sd / math.sqrt(n)
    lo, hi = mean - half, mean + half
    return {"n": n, "mean": mean, "sd": sd, "ci90": (lo, hi),
            "tost": {m: tost(lo, hi, m) for m in margins},
            "lower_bound_95": lo, "cost_bound": max(0.0, -lo),
            "mde": mde(sd, n)}
