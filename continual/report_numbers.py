"""
results/REPORT_NUMBERS.md for the capstone report, from saved files only.

    venv/bin/python -m continual.make_tables --only final    # first: tables and figures
    venv/bin/python -m continual.report_numbers [--track-a DIR]

Reads what make_tables.py wrote (results/tables/*.csv and *.json), the run
metadata (results/*/metrics.json), PREREG.md at HEAD and git history, and copies
results/figures/*.png to results/report_figs/. It computes no new statistic: it
picks columns from the saved tables and formats them per task order
(1234 / 1 / 2), replicate 0 with the replicate range in brackets. It never
pools task orders. Anything it can't find is written down as missing, never
filled in.

Table numbers are the repo's (FINAL_PACKET_SPEC §3): T13 teachers, T14
tolerance, T15 Flash, T15c/d common rows, T16 correction, T17 worst case, T18
equivalence, T19 label-space bounds.

Track A (sections 2 and 3) lives outside this repo. With --track-a DIR the
script embeds, verbatim, graph_stats_frozen.json, DEMO.md's timing section and
docs/screenshots/*.png from DIR; it parses nothing else from there.
"""
import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from continual import config

REPO = Path(__file__).resolve().parents[1]
SEEDS = (1234, 1, 2)
FINAL_SPEC = "FINAL_PACKET_SPEC"
PART_PLAN = {"2.1": "tolerance", "2.2-flash": "flash", "2.2-common": "common",
             "2.3": "correction", "2.4": "worstcase", "2.5B": "partb"}
PARTS = ("2.1", "2.2-flash", "2.2-common", "2.3", "2.4", "2.5B")
BROAD = "per:other_family"
FLASH_OWN = "per:friends"
TOL_LEVELS = {"tmix": (0, 71, 142, 213, 282), "umix": (0, 71, 142, 213, 282, 355)}
LEVEL_RATE = {0: "0", 71: "0.10", 142: "0.20", 213: "0.30", 282: "0.397", 355: "0.50"}


def level_track(curve: str, n: int) -> str:
    if n == 0:
        return "gold_I"
    if n == 282:
        return "teacher_I" if curve == "tmix" else "rand_I"
    return f"{curve}_{n}"


# ------------------------------------------------------------------ reading

def read_csv(path: Path) -> Optional[List[Dict[str, str]]]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout


def head_prereg() -> str:
    return git("show", "HEAD:PREREG.md")


def run_inventory(results_dir: Path) -> Dict[str, List[Dict]]:
    """FINAL_PACKET_SPEC runs by part: meta plus the run dir name."""
    out = defaultdict(list)
    for p in sorted(results_dir.glob("*/metrics.json")):
        meta = json.loads(p.read_text(encoding="utf-8")).get("meta", {})
        if meta.get("spec") == FINAL_SPEC:
            out[meta.get("part", "?")].append({**meta, "_dir": p.parent.name})
    return out


def output_commits() -> Dict[str, str]:
    """Run dir name -> the commit that first added its metrics.json."""
    out, cur = {}, None
    for line in git("log", "--diff-filter=A", "--format=@%h", "--name-only", "--",
                    "results/*/metrics.json").splitlines():
        if line.startswith("@"):
            cur = line[1:]
        elif line.strip():
            out[Path(line).parent.name] = cur      # log is newest first; keep the oldest add
    return out


# --------------------------------------------------------------- formatting

def fmt(vals: List[float], pct: bool = False) -> str:
    """Replicate 0, then [min, max] over replicates (make_tables.fv's format)."""
    if not vals:
        return "—"
    k = 100.0 if pct else 1.0
    one = (lambda v: f"{k * v + 0.0:.1f}") if pct else (lambda v: f"{v + 0.0:.3f}")   # no "-0.0"
    s = one(vals[0])
    return s + (f" [{one(min(vals))}, {one(max(vals))}]" if len(vals) > 1 else "")


def md_table(header: List[str], rows: List[List[str]]) -> List[str]:
    return [f"| {' | '.join(header)} |", f"|{'|'.join('---' for _ in header)}|"] + \
           [f"| {' | '.join(str(c) for c in r)} |" for r in rows]


class PerRun:
    """A make_tables per-run CSV (track, regime, seed, replicate, metrics...)."""

    def __init__(self, rows: List[Dict[str, str]]):
        self.by = defaultdict(list)
        for r in rows:
            self.by[(r["track"], r["regime"], int(r["seed"]))].append(r)
        for v in self.by.values():
            v.sort(key=lambda r: int(r["replicate"]))
        self.dirs = {r["run_dir"] for r in rows}

    def cell(self, track, regime, seed, field, pct=False) -> str:
        rows = self.by.get((track, regime, seed), [])
        return fmt([float(r[field]) for r in rows if r.get(field) not in (None, "")], pct)

    def cells(self, track, regime, metrics) -> List[str]:
        return [self.cell(track, regime, s, f, p) for _, f, p in metrics for s in SEEDS]


def metric_header(metrics) -> List[str]:
    return [f"{s} {name}" for name, _, _ in metrics for s in SEEDS]


def show(path: Path) -> str:
    p = path.resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def missing(path: Path, why: str) -> List[str]:
    return [f"**Not available.** `{show(path)}` is missing: {why}.", ""]


# ----------------------------------------------------------------- sections

class Report:
    def __init__(self, table_dir: Path, fig_dir: Path, out_fig: Path, results_dir: Path,
                 prereg: str):
        self.T, self.fig, self.out_fig, self.results = table_dir, fig_dir, out_fig, results_dir
        self.prereg = prereg
        self.part_b = "## Final packet, part B:" in prereg
        self.a2 = "## Final packet, part A2: gpt-oss" in prereg
        self.inv = run_inventory(results_dir)
        self.used_dirs = set()
        self.notes: List[str] = []       # anomalies found while building

    def why_missing(self, part: str) -> str:
        if not self.part_b:
            return "PREREG part B is not committed at HEAD, so this sweep has not run"
        n = len([r for r in self.inv.get(part, []) if r.get("dirty") is False])
        if n == 0:
            return f"no clean part {part} runs on disk yet"
        return f"{n} part {part} runs on disk but no table: run `make_tables --only final`"

    def per_run(self, name: str) -> Optional[PerRun]:
        rows = read_csv(self.T / f"{name}.csv")
        if rows is None:
            return None
        pr = PerRun(rows)
        self.used_dirs |= pr.dirs
        return pr

    def figure(self, name: str, alt: str) -> List[str]:
        if (self.out_fig / name).exists():
            return [f"![{alt}]({self.out_fig.name}/{name})", ""]
        return [f"*Figure `{name}` not built yet.*", ""]

    def comparisons(self, name: str, title: str) -> List[str]:
        rows = read_csv(self.T / f"{name}.csv")
        if rows is None:
            return []
        header = list(rows[0].keys())
        return [f"**{title}** (`{name}`; per task order, replicate 0 [range]; \"real\" = |Δ| > 0.03 "
                "and the replicate range doesn't cross zero; last column is the 2-of-3 rule)", ""] + \
            md_table(header, [[r[h] for h in header] for r in rows]) + [""]

    # ---- 1.1 tolerance
    def tolerance(self) -> List[str]:
        out = ["### 1.1 T14: noise-tolerance curve on I (§2.1)", ""]
        pr = self.per_run("T14_tolerance")
        if pr is None:
            return out + missing(self.T / "T14_tolerance.csv", self.why_missing("2.1")) + \
                self.figure("F3_tolerance_curve.png", "F3 tolerance curve")
        metrics = [("F1", "macro_f1", False), ("acc", "accuracy", False),
                   ("other_family %", "share_other_family", True)]
        out += ["n = noisy rows of 710. n = 0 is gold_I; n = 282 is teacher_I (tmix) or rand_I "
                "(umix), both from the RQ3 runs. umix_355 is rate 0.50. F1 = final 17-class test "
                "macro-F1, acc = test accuracy, other_family % = share of test predictions.", ""]
        for g in ("joint", "joint_balanced", "replay"):
            rows = [[c, n, LEVEL_RATE[n], level_track(c, n)] + pr.cells(level_track(c, n), g, metrics)
                    for c in ("tmix", "umix") for n in TOL_LEVELS[c]]
            out += [f"**{g}**", ""] + md_table(["curve", "n", "rate", "track"] + metric_header(metrics),
                                               rows) + [""]
        return out + self.figure("F3_tolerance_curve.png", "F3 tolerance curve")

    # ---- 1.2 Flash and common rows
    def flash(self) -> List[str]:
        out = ["### 1.2 T15: gemini-3.8-flash conditions on I_flash (§2.2)", ""]
        metrics = [("F1", "macro_f1", False), ("acc", "accuracy", False),
                   ("friends %", "share_flash_own", True), ("other_family %", "share_other_family", True)]
        pr = self.per_run("T15_flash")
        if pr is None:
            out += missing(self.T / "T15_flash.csv", self.why_missing("2.2-flash"))
        else:
            out += [f"I_flash = 1,122 rows, ε = 0.161. friends % = share of test predictions to "
                    f"{FLASH_OWN}, Flash's most over-predicted class (count ratio 1.63, T13b); "
                    f"other_family % = share to {BROAD}.", ""]
            for g in ("joint", "joint_balanced", "replay"):
                rows = [[c] + pr.cells(c, g, metrics) for c in
                        ("gold_I_flash", "teacher_I_flash", "perm_I_flash", "rand_I_flash")]
                out += [f"**{g}**", ""] + md_table(["track"] + metric_header(metrics), rows) + [""]
            out += self.comparisons("T15b_flash_comparisons", "T15b comparisons")
        out += ["#### Common rows (633 rows in both I and I_flash)", ""]
        pc = self.per_run("T15c_common")
        if pc is None:
            out += missing(self.T / "T15c_common.csv", self.why_missing("2.2-common"))
        else:
            for g in ("joint", "joint_balanced"):
                rows = [[c] + pc.cells(c, g, metrics) for c in
                        ("flashlite_common", "flash_common", "gold_common")]
                out += [f"**{g}**", ""] + md_table(["track"] + metric_header(metrics), rows) + [""]
            out += self.comparisons("T15d_common_comparisons", "T15d comparisons")
        return out + self.figure("F4_count_ratios.png", "F4 per-class count ratios")

    # ---- 1.3 correction
    def correction(self) -> List[str]:
        out = ["### 1.3 T16: forward correction on I (§2.3)", ""]
        pr = self.per_run("T16_correction")
        if pr is None:
            return out + missing(self.T / "T16_correction.csv", self.why_missing("2.3"))
        metrics = [("F1", "macro_f1", False), ("acc", "accuracy", False),
                   ("gap recovered %", "gap_recovered", True)]
        out += ["Gap recovered = (F1(track) − F1(teacher_I)) / (F1(gold_I) − F1(teacher_I)), same "
                "regime, task order and replicate (PREREG 25's definition). It is unstable where the "
                "gap is small, so read it next to T16b's gold_I − teacher_I row.", ""]
        for g in ("joint", "joint_balanced"):
            rows = [[c] + pr.cells(c, g, metrics) for c in
                    ("gold_I", "teacher_I", "relabel_S", "fc_S", "fc_S_relabel", "fc_oracle")]
            out += [f"**{g}**", ""] + md_table(["track"] + metric_header(metrics), rows) + [""]
        return out + self.comparisons("T16b_correction_comparisons", "T16b comparisons")

    # ---- 1.4 worst case
    def worst(self) -> List[str]:
        out = ["### 1.4 T17: single-target worst case on I (§2.4)", ""]
        pr = self.per_run("T17_worst_case")
        if pr is None:
            return out + missing(self.T / "T17_worst_case.csv", self.why_missing("2.4"))
        metrics = [("F1", "macro_f1", False), ("acc", "accuracy", False),
                   ("other_family %", "share_other_family", True)]
        for g in ("joint", "joint_balanced", "replay"):
            rows = [[c] + pr.cells(c, g, metrics) for c in
                    ("gold_I", "teacher_I", "rand_I", "single_rand", "single_near")]
            out += [f"**{g}**", ""] + md_table(["track"] + metric_header(metrics), rows) + [""]
        return out + self.comparisons("T17b_worst_case_comparisons", "T17b comparisons")

    # ---- 1.5 equivalence
    def equivalence(self) -> List[str]:
        out = ["### 1.5 T18: equivalence and resolution (§2.5)", "",
               "Mean difference in final macro-F1, 90% CI, TOST at δ = 0.03 (primary) and 0.05, the "
               "one-sided cost bound max(0, −L) and the MDE (80% power, two-sided 0.05).", ""]
        cols = ["regime", "comparison", "mean", "90% CI", "TOST 0.03", "TOST 0.05", "cost bound", "MDE"]
        a = read_csv(self.T / "T18_resolution_partA.csv")
        out += ["**Part A** (RQ3 runs; unit = task order, n = 3, each the mean of its 3 inits)", ""]
        if a is None:
            out += missing(self.T / "T18_resolution_partA.csv",
                           "held back until PREREG part B is committed (Gate 2 item 4)"
                           if not self.part_b else "run `make_tables --only final`")
        else:
            prim = [r for r in a if r["unit"].startswith("task order")]
            out += md_table(cols, [[r[c] for c in cols] for r in prim]) + [
                "", "The 9-run pooled version (secondary) is in `T18_resolution_partA.csv`; it pools "
                "task orders, so it is left out here.", ""]
        b = read_csv(self.T / "T18_resolution_partB.csv")
        out += ["**Part B** (split 1234 only; unit = draw, n = 10, each the mean of its 5 inits)", ""]
        if b is None:
            out += missing(self.T / "T18_resolution_partB.csv", self.why_missing("2.5B"))
        else:
            out += md_table(["n draws"] + cols, [[r["n draws"]] + [r[c] for c in cols] for r in b]) + [""]
        return out

    # ---- 1.6 scoring
    def scoring(self) -> List[str]:
        out = ["### 1.6 PREREG scoring, lines 18 onward", ""]
        a = read_csv(self.T / "prereg_outcomes_final_a.csv")
        if a is not None:
            out += ["**Part A (18 to 20), scored at Gate 2 on labels only:**", ""] + \
                md_table(["line", "prediction", "outcome", "verdict"],
                         [[r["line"], r["prediction"], r["outcome"], verdict(r["verdict"])] for r in a]) + [""]
        b = read_csv(self.T / "prereg_outcomes_final.csv")
        out += ["**Part B (21 to 29):**", ""]
        if b is None:
            why = ("PREREG part B is not committed at HEAD, so nothing is scored"
                   if not self.part_b else "run the sweeps, then `make_tables --only final`")
            out += missing(self.T / "prereg_outcomes_final.csv", why)
        else:
            out += md_table(["line", "prediction", "outcome", "verdict"],
                            [[r["line"], r["prediction"], r["outcome"], verdict(r["verdict"])]
                             for r in b]) + [""]
            fr = self.T / "prereg_outcomes_final_framing.json"
            if fr.exists():
                br = json.loads(fr.read_text(encoding="utf-8"))["branches"]
                out += ["**Framing-map branches that apply:**", ""] + [f"- {x}" for x in br] + [""]
            else:
                out += missing(fr, "rerun `make_tables --only final`")
        return out

    # ---- 1.7 run details and anomalies
    def run_details(self) -> List[str]:
        from continual.run_all import final_plan, partb_plan
        out = ["### 1.7 Run details", ""]
        commits = output_commits()
        expected = {p: len(final_plan(PART_PLAN[p], list(SEEDS), [0, 1, 2])) for p in PARTS if p != "2.5B"}
        expected["2.5B"] = len(partb_plan())
        rows, total = [], 0
        for p in PARTS + ("2.8-T19",):
            runs = self.inv.get(p, [])
            clean = [r for r in runs if r.get("dirty") is False]
            dirty = len(runs) - len(clean)
            total += len(clean)
            code = ", ".join(f"`{h}` ({n})" for h, n in Counter(r["git_hash"] for r in clean).items()) or "—"
            outc = Counter(commits.get(r["_dir"], "not committed") for r in clean)
            outs = ", ".join(f"`{h}` ({n})" if h != "not committed" else f"not committed ({n})"
                             for h, n in outc.items()) or "—"
            exp = expected.get(p, 6)
            rows.append([p, PART_PLAN.get(p, "t19"), exp, len(clean), code, outs])
            if dirty:
                self.notes.append(f"part {p}: {dirty} dirty run(s) on disk (make_tables ignores them)")
            if clean and len(clean) != exp:
                self.notes.append(f"part {p}: {len(clean)} clean runs, plan has {exp}")
            if len({r['git_hash'] for r in clean}) > 1:
                self.notes.append(f"part {p}: runs at more than one code commit")
        out += md_table(["part", "plan", "planned", "clean runs", "code commit (runs)",
                         "output commit (runs)"], rows)
        endpoint = Counter()
        final_dirs = {r["_dir"] for rs in self.inv.values() for r in rs}
        for d in sorted(self.used_dirs - final_dirs):
            mp = self.results / d / "metrics.json"
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))["meta"]
                endpoint[(m.get("spec"), m.get("git_hash"), commits.get(d, "not committed"))] += 1
            else:
                self.notes.append(f"a table cites run dir {d}, which is not on disk (stale table?)")
        n_sweep = sum(expected.values())
        out += ["", f"Final-packet runs on disk (clean): **{total}** of {n_sweep + 6} planned "
                f"({n_sweep} sweep runs + 6 T19 reproductions)."]
        for (spec, h, oc), n in endpoint.items():
            out += [f"Reused endpoint runs cited by the tables: {n} from {spec} at code `{h}`, outputs `{oc}`."]
        out += ["", f"**gpt-oss-20b:** {self.gptoss(total, expected)}", ""]
        return out

    def gptoss(self, total: int, expected: Dict[str, int]) -> str:
        runs = sum(1 for rs in self.inv.values() for r in rs if str(r.get("track", "")).endswith("_gptoss"))
        labelled = (REPO / "data" / "labeled" / "openai__gpt-oss-20b").exists()
        if runs:
            return f"ran ({runs} runs)."
        if labelled:
            return "relabelled, but no runs."
        done = all(len([r for r in self.inv.get(p, []) if r.get("dirty") is False]) == expected[p]
                   for p in PARTS)
        a2 = "committed" if self.a2 else "not committed"
        if done:
            return (f"not run; **cut** under the work order (last, cut first). PREREG part A2 is {a2}. "
                    "It goes in the recap as a limitation.")
        return (f"not run yet. PREREG part A2 is {a2} at HEAD; it is last in the work order and cut "
                "first if time runs short.")

    def anomalies(self) -> List[str]:
        out = ["### 1.8 Anomalies and checks", ""]
        cs = self.T / "final_condition_stats.md"
        if cs.exists():
            z = [l for l in cs.read_text(encoding="utf-8").splitlines() if l.startswith("- Zero-count classes:")]
            out += [f"- Condition stats (Gate 2): {z[0][2:] if z else 'zero-count line not found'}"]
        t19 = [r for r in self.inv.get("2.8-T19", []) if r.get("dirty") is False]
        if t19:
            from continual.run_all import t19_check
            bad = [f"{r['track']}/{r['seed']}: {why}" for r in t19
                   if (why := t19_check(self.results / r["_dir"], r["track"], r["seed"])) is not None]
            out += [f"- T19 reproductions: {len(t19)} of 6 present, "
                    + ("all match the saved baselines exactly." if not bad else "MISMATCH: " + "; ".join(bad))]
            self.notes += [f"T19 mismatch {b}" for b in bad]
        out += [f"- {n}" for n in self.notes] or []
        if not self.notes:
            out += ["- Run inventory: nothing off (no dirty runs, no mixed commits, no missing run dirs)."]
        return out + [""]


def verdict(v: str) -> str:
    w = v.strip()
    return "HELD" if w in ("HELD", "holds") else "FAILED" + (w[5:] if w.startswith("fails:") else "") \
        if w.startswith(("FAILED", "fails")) else w


# ------------------------------------------------------------------ Track A

TRACK_A_NEEDED = [
    "graph_stats_frozen.json (entities, relations, `discussed` share, structural checks)",
    "a per-meeting source list (synthetic Edge-TTS or AMI) for the 5 meetings",
    "a saved copy of GET /labels/summary, plus the 30-triple label file(s), one per annotator",
    "the held-out QA file (questions, judging rule, per-answer verdict and route) at a commit, "
    "with the frozen similarity floor and the no-match meetings",
    "the GPU-prices answers: Gate 1 and final /ask",
    "DEMO.md (fresh-meeting stage timings) and docs/screenshots/*.png (Meetings, Meeting view, "
    "Graph, Ask)",
]


def track_a(root: Optional[Path], out_fig: Path) -> List[str]:
    out = ["## 2. Track A", ""]
    if root is None or not root.exists():
        out += ["**Not available.** The Track A sources are not in this repo, and no `--track-a DIR` "
                "was given" + (f" (`{root}` does not exist)" if root else "") + ". Nothing in sections 2 "
                "and 3 can be filled until these saved files are supplied:", ""]
        out += [f"- {x}" for x in TRACK_A_NEEDED] + ["", "## 3. Screenshots", "",
                                                    "**Not available**, for the same reason.", ""]
        return out
    gs = sorted(root.rglob("graph_stats_frozen.json"))
    out += ["### 2.1 Frozen graph stats", ""]
    out += ([f"`{gs[0].relative_to(root)}`, verbatim:", "", "```json",
             json.dumps(json.loads(gs[0].read_text(encoding="utf-8")), indent=2), "```", ""]
            if gs else ["**Not available.** No graph_stats_frozen.json under the given directory.", ""])
    out += ["### 2.2 to 2.6", "", "Not parsed by this script (the formats live in the Track A repo). "
            "Needed as saved files:", ""] + [f"- {x}" for x in TRACK_A_NEEDED[1:5]] + [""]
    out += ["## 3. Screenshots", ""]
    shots = sorted((root / "docs" / "screenshots").glob("*.png")) if (root / "docs" / "screenshots").exists() else []
    if shots:
        dst = out_fig / "screenshots"
        dst.mkdir(parents=True, exist_ok=True)
        for p in shots:
            shutil.copy2(p, dst / p.name)
            out += [f"![{p.stem}]({out_fig.name}/screenshots/{p.name})", ""]
    else:
        out += ["**Not available.** No docs/screenshots/*.png under the given directory.", ""]
    demo = sorted(root.rglob("DEMO.md"))
    if demo:
        lines, keep, sec = demo[0].read_text(encoding="utf-8").splitlines(), False, []
        for l in lines:
            if l.startswith("#"):
                keep = "timing" in l.lower()
            if keep:
                sec.append(l)
        out += ["### Stage timings (DEMO.md, verbatim)", ""] + (sec or ["*No heading with 'timing' in DEMO.md.*"]) + [""]
    else:
        out += ["**Stage timings not available.** No DEMO.md under the given directory.", ""]
    return out


# --------------------------------------------------------------------- main

def build(table_dir: Path, fig_dir: Path, out_md: Path, results_dir: Path,
          prereg: Optional[str] = None, track_a_root: Optional[Path] = None) -> str:
    out_fig = out_md.parent / "report_figs"
    out_fig.mkdir(parents=True, exist_ok=True)
    copied = []
    for p in sorted(fig_dir.glob("*.png")):
        shutil.copy2(p, out_fig / p.name)
        copied.append(p.name)
    prereg = head_prereg() if prereg is None else prereg
    R = Report(table_dir, fig_dir, out_fig, results_dir, prereg)
    head = git("rev-parse", "--short", "HEAD").strip() or "?"
    dirty = bool(git("status", "--porcelain", "--", ".", ":!results").strip())
    body = (R.tolerance() + R.flash() + R.correction() + R.worst() + R.equivalence()
            + R.scoring() + R.run_details() + R.anomalies())
    top = ["# Report numbers", "",
           f"Generated {date.today().isoformat()} by `continual/report_numbers.py` from saved files only, "
           f"at pipeline HEAD `{head}`{' (code tree dirty)' if dirty else ''}. Do not edit by hand; rerun it.",
           "",
           "- Every value is per task order (1234 / 1 / 2): replicate 0, with the replicate range in "
           "brackets. Nothing is averaged across task orders.",
           "- Table numbers are the repo's: T14 tolerance, T15 Flash (T15c/d common rows), T16 "
           "correction, T17 worst case, T18 equivalence.",
           f"- PREREG part B at HEAD: **{'committed' if R.part_b else 'not committed'}**."
           + ("" if R.part_b else " No final-packet sweep has run, so sections 1.1 to 1.5 and lines "
              "21 to 29 are empty by design."),
           f"- Figures copied to `{out_fig.relative_to(out_md.parent)}/`: "
           + (", ".join(copied) if copied else "none"), "", "## 1. Final packet", ""]
    text = "\n".join(top + body + track_a(track_a_root, out_fig)) + "\n"
    out_md.write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description="results/REPORT_NUMBERS.md from saved files")
    ap.add_argument("--track-a", type=Path, default=None, help="Track A repo root (optional)")
    args = ap.parse_args()
    R = config.RESULTS_DIR
    out = R / "REPORT_NUMBERS.md"
    build(R / "tables", R / "figures", out, R, track_a_root=args.track_a)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
