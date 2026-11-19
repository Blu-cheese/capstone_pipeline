"""
Final packet pre-registration: part A's thresholds, part B's scoring block and
the run guard (FINAL_PACKET_SPEC §4, Gate 2).

Part A (lines 18 to 20) is prose, committed at a5039ac. Its numbers are read
from the committed text with fixed patterns (parse_part_a); if the wording at
HEAD doesn't match them, scoring refuses rather than guessing.

Part B (lines 21 to 29) carries a machine-readable block inside its own section,
"## Final packet, part B: ..." (values below are examples, not predictions):

    final-scoring:
      line21              = real_from 142 higher
      line22_curve        = umix
      line22_shape        = flat_until 142
      line22_tol_rate     = 0.20
      line23_tmix_from    = 213
      line23_umix         = never
      line24              = not_real
      line25_fc_S         = does_not
      line25_fc_S_relabel = does_not
      line25_oracle_pct   = 50
      line26_near_gap     = 0.10
      line26_rand_gap     = 0.05
      line26_bal_pct      = 50
      line27_d03          = inconclusive
      line27_d05          = equivalent
      line27_bound        = 0.03
      line27_mde          = 0.02
      line27_mde_tol      = 0.01
      line29              = same

Allowed values:
  line21             not_real | real_from <n> <higher|lower>, n in 71 142 213
                     (higher: tmix_n scores higher than umix_n)
  line22_curve       umix | tmix
  line22_shape       linear | flat | flat_until <n>, n in 71 142 213 282 (and 355 for umix)
  line22_tol_rate    0 | 0.10 | 0.20 | 0.30 | 0.397 (and 0.50 for umix)
  line23_tmix_from   never | <n>, n in 71 142 213 282
  line23_umix        never | from <n>, n in 71 142 213 282 355
  line24             not_real | real_positive | real_negative   (teacher_I_flash - rand_I_flash)
  line25_fc_S, line25_fc_S_relabel   beats | does_not   (vs relabel_S)
  line29             higher | same | lower    (flash_common vs flashlite_common)
  every other key    a number (pct keys in percent, the rest in macro-F1)

Part B2 (gpt-oss, only if it runs) is its own section, "## Final packet, part
B2: gpt-oss", with a "final-scoring-b2:" block holding line24b (same values as
line24, for teacher_I_gptoss - rand_I_gptoss). It is optional: without it the
gpt-oss line is reported as not run.

How each line is scored is fixed in make_tables.py (final packet section).
"""

import re
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent
PART_A_HEADING = "## Final packet, part A:"
PART_B_HEADING = "## Final packet, part B:"
PART_B2_HEADING = "## Final packet, part B2: gpt-oss"
TOL_N = (71, 142, 213)
CURVE_N = {"umix": (71, 142, 213, 282, 355), "tmix": (71, 142, 213, 282)}
LEVEL_RATE = {0: 0.0, 71: 0.10, 142: 0.20, 213: 0.30, 282: 0.397, 355: 0.50}
NUMBER_KEYS = ("line25_oracle_pct", "line26_near_gap", "line26_rand_gap", "line26_bal_pct",
               "line27_bound", "line27_mde", "line27_mde_tol")
KEYS = ("line21", "line22_curve", "line22_shape", "line22_tol_rate", "line23_tmix_from",
        "line23_umix", "line24", "line25_fc_S", "line25_fc_S_relabel") + NUMBER_KEYS[:4] + \
       ("line27_d03", "line27_d05") + NUMBER_KEYS[4:] + ("line29",)
EQUIV = ("equivalent", "not_equivalent", "inconclusive")
DIRECTION = ("not_real", "real_positive", "real_negative")
# which keys each run plan needs (run_all refuses a plan whose lines are missing)
PLAN_KEYS = {"tolerance": ("line21", "line22_curve", "line22_shape", "line22_tol_rate",
                           "line23_tmix_from", "line23_umix"),
             "flash": ("line24",), "common": ("line29",),
             "correction": ("line25_fc_S", "line25_fc_S_relabel", "line25_oracle_pct"),
             "worstcase": ("line26_near_gap", "line26_rand_gap", "line26_bal_pct"),
             "partb": ("line27_d03", "line27_d05", "line27_bound", "line27_mde",
                       "line27_mde_tol")}


def head_prereg() -> str:
    return subprocess.run(["git", "show", "HEAD:PREREG.md"], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout


def section(text: str, heading: str) -> str:
    i = text.find(heading)
    if i < 0:
        raise ValueError(f"no '{heading}' section")
    j = text.find("\n## ", i + len(heading))
    return text[i:] if j < 0 else text[i:j]


# ------------------------------------------------------------------ part A

def parse_part_a(text: str) -> Dict:
    """Lines 18 to 20's numbers and class, from the committed prose."""
    sec = " ".join(section(text, PART_A_HEADING).split())       # one line, single spaces
    pats = {
        "line18_ratio": r"18\. Collapse: \(a\) gemini-3\.8-flash has at least one of the 17 "
                        r"classes with a count ratio of at least ([0-9.]+)\.",
        "line18_class": r"\(b\) The class with its highest ratio among the 17 is ([a-z]+:[a-z_/]+)\.",
        "line19": r"19\. Error rate on the both-in-17 rows: gemini-3\.8-flash between "
                  r"([0-9.]+) and ([0-9.]+)",
        "line20": r"20\. Rowset size: \|I_flash\| between ([0-9,]+) and ([0-9,]+)",
        "measure": r"counted over all ([0-9,]+) rows",
    }
    out = {}
    for k, p in pats.items():
        m = re.search(p, sec)
        if not m:
            raise ValueError(f"part A at HEAD doesn't match the {k} pattern; scoring refuses")
        out[k] = m.groups()
    return {"line18_ratio": float(out["line18_ratio"][0]),
            "line18_class": out["line18_class"][0],
            "line19_lo": float(out["line19"][0]), "line19_hi": float(out["line19"][1]),
            "line20_lo": int(out["line20"][0].replace(",", "")),
            "line20_hi": int(out["line20"][1].replace(",", "")),
            "rows": int(out["measure"][0].replace(",", ""))}


# ------------------------------------------------------------------ part B

def _block(sec: str, name: str) -> Dict[str, str]:
    lines = sec.splitlines()
    try:
        start = next(k for k, l in enumerate(lines) if l.strip() == f"{name}:")
    except StopIteration:
        raise ValueError(f"no '{name}:' block")
    raw: Dict[str, str] = {}
    for l in lines[start + 1:]:
        m = re.fullmatch(r"\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*", l)
        if not m:
            break
        if m.group(1) in raw:
            raise ValueError(f"{m.group(1)} given twice")
        raw[m.group(1)] = m.group(2)
    return raw


def _num(k: str, v: str) -> float:
    try:
        return float(v.replace("−", "-").rstrip("%"))
    except ValueError:
        raise ValueError(f"{k} must be a number, got {v!r}")


def parse_scoring(sec: str) -> Dict:
    """Parse part B's final-scoring block. Raises ValueError on anything malformed."""
    raw = _block(sec, "final-scoring")
    missing = [k for k in KEYS if k not in raw]
    unknown = [k for k in raw if k not in KEYS]
    if missing or unknown:
        raise ValueError(f"final-scoring block: missing {missing}, unknown {unknown}")
    out: Dict = {k: _num(k, raw[k]) for k in NUMBER_KEYS}

    v = raw["line21"].split()
    if v == ["not_real"]:
        out["line21"] = ("not_real", None, None)
    elif len(v) == 3 and v[0] == "real_from" and v[1].isdigit() and int(v[1]) in TOL_N \
            and v[2] in ("higher", "lower"):
        out["line21"] = ("real_from", int(v[1]), v[2])
    else:
        raise ValueError(f"line21 must be not_real or 'real_from <n> higher|lower', got {raw['line21']!r}")

    curve = raw["line22_curve"]
    if curve not in CURVE_N:
        raise ValueError("line22_curve must be umix or tmix")
    out["line22_curve"] = curve
    v = raw["line22_shape"].split()
    if v in (["linear"], ["flat"]):
        out["line22_shape"] = (v[0], None)
    elif len(v) == 2 and v[0] == "flat_until" and v[1].isdigit() and int(v[1]) in CURVE_N[curve]:
        out["line22_shape"] = ("flat_until", int(v[1]))
    else:
        raise ValueError(f"line22_shape must be linear, flat or 'flat_until <n>' (n on the "
                         f"{curve} curve), got {raw['line22_shape']!r}")
    rate = _num("line22_tol_rate", raw["line22_tol_rate"])
    allowed = [0.0] + [LEVEL_RATE[n] for n in CURVE_N[curve]]
    if not any(abs(rate - a) < 1e-9 for a in allowed):
        raise ValueError(f"line22_tol_rate must be one of {allowed} for {curve}")
    out["line22_tol_rate"] = rate

    v = raw["line23_tmix_from"]
    if v == "never":
        out["line23_tmix_from"] = None
    elif v.isdigit() and int(v) in CURVE_N["tmix"]:
        out["line23_tmix_from"] = int(v)
    else:
        raise ValueError(f"line23_tmix_from must be never or one of {CURVE_N['tmix']}")
    v = raw["line23_umix"].split()
    if v == ["never"]:
        out["line23_umix"] = None
    elif len(v) == 2 and v[0] == "from" and v[1].isdigit() and int(v[1]) in CURVE_N["umix"]:
        out["line23_umix"] = int(v[1])
    else:
        raise ValueError(f"line23_umix must be never or 'from <n>', got {raw['line23_umix']!r}")

    if raw["line24"] not in DIRECTION:
        raise ValueError(f"line24 must be one of {DIRECTION}")
    out["line24"] = raw["line24"]
    for k in ("line25_fc_S", "line25_fc_S_relabel"):
        if raw[k] not in ("beats", "does_not"):
            raise ValueError(f"{k} must be beats or does_not")
        out[k] = raw[k]
    for k in ("line27_d03", "line27_d05"):
        if raw[k] not in EQUIV:
            raise ValueError(f"{k} must be one of {EQUIV}")
        out[k] = raw[k]
    if raw["line29"] not in ("higher", "same", "lower"):
        raise ValueError("line29 must be higher, same or lower")
    out["line29"] = raw["line29"]
    return out


def parse_b2(text: str) -> Optional[Dict]:
    """Part B2 (gpt-oss) if committed, else None."""
    try:
        sec = section(text, PART_B2_HEADING)
    except ValueError:
        return None
    raw = _block(sec, "final-scoring-b2")
    if set(raw) != {"line24b"} or raw["line24b"] not in DIRECTION:
        raise ValueError(f"final-scoring-b2 must hold exactly line24b in {DIRECTION}")
    return {"line24b": raw["line24b"]}


def prereg_final_ready(text: str = None, plan: Optional[str] = None) -> Tuple[bool, str]:
    """(ok, why). Reads PREREG.md at HEAD unless text is given (tests)."""
    try:
        text = head_prereg() if text is None else text
    except Exception:
        return False, "PREREG.md is not committed"
    if "____" in text or "YYYY-MM-DD" in text:
        return False, "PREREG.md at HEAD still has blanks"
    try:
        parse_part_a(text)
        pred = parse_scoring(section(text, PART_B_HEADING))
        parse_b2(text)
    except ValueError as e:
        return False, f"PREREG.md at HEAD: {e}"
    if plan is not None and plan not in PLAN_KEYS:
        return False, f"unknown final-packet plan {plan!r}"
    if plan is not None and any(k not in pred for k in PLAN_KEYS[plan]):
        return False, f"part B has no line for the {plan} plan"
    return True, ""
