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
GAP_TOL = 5.0        # s; a longer pause between consecutive runs of a sweep is idle time, not compute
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
        out = ["### 1.8 Anomalies and checks (whole report)", ""]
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


def short(name: str) -> str:
    return name.split(":", 1)[-1]


# --------------------------------------------------------- Phase 7 (RQ2)

class Phase7:
    """Sections 2 and 3: Phase 7 tables, per-class F1 under joint, figures."""

    def __init__(self, R: "Report"):
        self.R, self.T = R, R.T

    def embed(self, name: str) -> List[str]:
        """A make_tables .md table, verbatim apart from its header lines."""
        p = self.T / f"{name}.md"
        if not p.exists():
            return missing(p, "run `make_tables`")
        lines = p.read_text(encoding="utf-8").splitlines()
        body = [l for l in lines[1:] if not l.startswith("Generated by")]
        while body and not body[0].strip():
            body.pop(0)
        return [f"**{lines[0].lstrip('# ').strip()}** (`{name}`)", ""] + body + [""]

    def provenance(self, name: str) -> str:
        rows = read_csv(self.T / f"{name}.csv") or []
        commits = output_commits()
        c = Counter()
        for r in rows:
            mp = self.R.results / r.get("run_dir", "") / "metrics.json"
            if r.get("run_dir") and mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))["meta"]
                c[(m.get("git_hash"), commits.get(r["run_dir"], "not committed"))] += 1
        return "; ".join(f"{n} runs at code `{h}`, outputs `{o}`" for (h, o), n in c.items()) or "—"

    def section(self) -> List[str]:
        out = ["## 2. Phase 7: continual learning under teacher vs gold labels (RQ2)", "",
               f"36 runs: naive / replay / FKD × gold / teacher × 3 task orders, primary schedule, plus "
               f"the fixed-schedule ablation. Provenance (T1): {self.provenance('T1_main')}. Each task "
               "order is its own column; the degenerate task (per:alternate_names) sits in a different "
               "position per order, which is why nothing is averaged.", ""]
        out += ["### 2.1 ACC, BWT and forgetting per task (T1, T1b)", ""] + self.embed("T1_main") + \
            self.embed("T1b_accuracy")
        out += ["### 2.2 Accuracy after each task (T2)", ""] + self.embed("T2_observed_accuracy")
        out += self.figure("acc_after_each_task.png", "ACC_f1 after each task",
                           "ACC_f1 (macro-F1, mean of R row t) after each task, one panel per track and task "
                           "order; the shaded band is the degenerate task. The file name says acc, but the "
                           "y axis is macro-F1; T2 above is the accuracy version.")
        out += ["### 2.3 Confusable pairs (T4)", ""] + self.pairs() + self.classes()
        out += ["### 2.4 Memory purity and the broad class (T5)", ""] + self.embed("T5a_buffer_purity") + \
            self.embed("T5b_broad_class_share")
        out += self.figure("confusion_seed1234_teacher.png", "Teacher-track confusion, task order 1234",
                           self.confusion_caption("teacher"))
        out += self.figure("confusion_seed1234_gold.png", "Gold-track confusion, task order 1234",
                           self.confusion_caption("gold"))
        out += ["### 2.5 Fixed-schedule control (T6)", ""] + self.fkd_gap() + self.embed("T6_fixed_schedule")
        out += ["### 2.6 RQ3: replay − joint by label condition", ""]
        out += self.figure("rq3_delta_replay.png", "RQ3 delta replay",
                           "Δ_replay = replay − joint final macro-F1, per label condition and task order "
                           "(marker = replicate 0, vertical line = replicate range). Shaded band: |Δ| ≤ 0.03, "
                           "not a real difference. 162 RQ3 runs.")
        return out

    def fkd_gap(self) -> List[str]:
        """FKD − replay ACC_f1 per cell on the fixed schedule, from T6's CSV."""
        rows = read_csv(self.T / "T6_fixed_schedule.csv")
        if rows is None:
            return []
        acc = {(r["track"], int(r["seed"]), r["regime"]): float(r["ACC_f1"]) for r in rows}
        cells = [f"{tr} {s} {round(acc[(tr, s, 'fkd')] - acc[(tr, s, 'replay')], 3) + 0.0:+.3f}"
                 for tr in ("gold", "teacher") for s in SEEDS
                 if (tr, s, "fkd") in acc and (tr, s, "replay") in acc]
        return ["The control RQ2's FKD result rests on (not in the request, included for that reason). "
                "FKD − replay ACC_f1 on the fixed 10-epoch replay stage, per cell: " + ", ".join(cells) + ".", ""]

    def figure(self, name: str, alt: str, caption: str) -> List[str]:
        return self.R.figure(name, alt)[:1] + ([f"*{caption}*", ""] if (self.R.out_fig / name).exists() else [""])

    def confusion_caption(self, track: str) -> str:
        b = {(r["seed"], r["regime"]): r for r in read_csv(self.T / "T5b_broad_class_share.csv") or []}
        rep = b.get(("1234", "replay"))
        base = ("Row-normalised confusion on the pooled seen test set, task order 1234, replay (top) and "
                "FKD (bottom), after task 0 (left) and after the last task (right). ")
        if track == "teacher" and rep:
            return base + (f"After task 0 the other_family column is the collapse: {100 * float(rep['share_t0']):.0f}% of "
                           f"test predictions go to other_family against a gold share of "
                           f"{100 * float(rep['gold_share_t0']):.1f}% (T5b). After the last task replay has "
                           f"cut it to {100 * float(rep['share_t2']):.1f}%, and girl/boyfriend, learned in "
                           "the last task, draws errors instead; the gold track shows that column too, so it "
                           "is recency, not the teacher. Replay and FKD panels look alike (FKD ≈ replay).")
        if track == "gold":
            return base + ("No other_family column after task 0: the diagonal holds. After the last task "
                           "girl/boyfriend (learned last) draws errors here as well.")
        return base

    def pairs(self) -> List[str]:
        rows = read_csv(self.T / "T4_analogous_pairs.csv")
        if rows is None:
            return missing(self.T / "T4_analogous_pairs.csv", "run `make_tables`")
        by = {(r["track"], r["regime"], r["a"], r["b"], int(r["seed"])): r for r in rows}
        keys = list(dict.fromkeys((r["track"], r["regime"], r["a"], r["b"]) for r in rows
                                  if r["cross_task"] == "True"))
        out_rows = []
        for tr, rg, a, b in keys:
            cells = []
            for s in SEEDS:
                r = by.get((tr, rg, a, b, s))
                if r is None or r["cross_task"] != "True":
                    cells.append("same task")
                else:
                    cells.append(f"{short(r['earlier'])} {float(r['drop_earlier']):.3f} "
                                 f"(t{r['task_a']}/t{r['task_b']})")
            out_rows.append([tr, rg, f"{short(a)} ↔ {short(b)}"] + cells)
        return ["**Analogous pairs: F1 lost by the earlier-learned member** (from `T4_analogous_pairs`; "
                "cell = earlier member, F1 first − F1 final, tasks of the two members)", ""] + \
            md_table(["track", "regime", "pair"] + [f"order {s}" for s in SEEDS], out_rows) + [""]

    def classes(self) -> List[str]:
        rows = read_csv(self.T / "T4_analogous_classes.csv")
        if rows is None:
            return missing(self.T / "T4_analogous_classes.csv", "run `make_tables`")
        by = {(r["track"], r["regime"], r["class"], int(r["seed"])): r for r in rows}
        keys = list(dict.fromkeys((r["track"], r["regime"], r["class"]) for r in rows))
        out_rows = [[tr, rg, short(c)] + [
            (lambda r: f"{float(r['f1_first']):.3f} → {float(r['f1_final']):.3f} (t{r['learned_task']})"
             if r else "—")(by.get((tr, rg, c, s))) for s in SEEDS] for tr, rg, c in keys]
        return ["**Per-class F1 on the confusable classes** (from `T4_analogous_classes`; cell = F1 when "
                "learned → F1 after the last task, task learned)", ""] + \
            md_table(["track", "regime", "class"] + [f"order {s}" for s in SEEDS], out_rows) + [""]

    # ---- 3. per-class F1 under joint
    def per_class(self) -> List[str]:
        out = ["## 3. Per-class test F1, gold vs teacher, joint training", ""]
        base = {}
        for s in SEEDS:
            p = self.R.results / f"joint_baseline_seed{s}.json"
            if not p.exists():
                return out + missing(p, "joint baselines not on disk")
            base[s] = json.loads(p.read_text(encoding="utf-8"))
        names = base[SEEDS[0]]["relations"]
        lc = {r["label"]: r for r in read_csv(self.R.results / "exports" / "label_counts.csv") or []}
        cnt = lambda c, k: int(lc[c][k]) if c in lc else None
        if lc:
            gsum = sum(cnt(c, "gold_count") or 0 for c in names)
            tsum = sum(cnt(c, "teacher_count") or 0 for c in names)
            ntr = {t: base[SEEDS[0]]["tracks"][t]["train_examples"] for t in ("gold", "teacher")}
            if (gsum, tsum) != (ntr["gold"], ntr["teacher"]):
                self.R.notes.append(f"label_counts.csv sums ({gsum}, {tsum}) ≠ train examples {ntr}")
        order = sorted(names, key=lambda c: -(cnt(c, "gold_count") or 0))
        rows = []
        for c in order:
            row = [short(c), cnt(c, "gold_count"), cnt(c, "teacher_count")]
            for s in SEEDS:
                g = base[s]["tracks"]["gold"]["per_class_f1"][c]
                t = base[s]["tracks"]["teacher"]["per_class_f1"][c]
                row += [f"{g:.3f}", f"{t:.3f}", f"{t - g:+.3f}"]
            rows.append(row)
        head = ["class", "gold train rows", "teacher train rows"] + \
            [f"{s} {k}" for s in SEEDS for k in ("gold", "teacher", "Δ")]
        out += ["Full tracks: gold trains on 1,327 rows, the teacher track on 879, both evaluated on the "
                "same 1,144 gold test pairs. Sorted by gold training rows. Δ = teacher − gold. Train "
                "counts from `results/exports/label_counts.csv`; F1 from `results/joint_baseline_seed*.json`.", ""]
        out += md_table(head, rows) + [""]
        summ = []
        for s in SEEDS:
            tr = base[s]["tracks"]
            drops = sorted(names, key=lambda c: tr["teacher"]["per_class_f1"][c] - tr["gold"]["per_class_f1"][c])
            summ.append(f"- Order {s}: macro-F1 gold {tr['gold']['test_macro_f1']:.3f} / teacher "
                        f"{tr['teacher']['test_macro_f1']:.3f}; accuracy gold {tr['gold']['test_accuracy']:.3f} / "
                        f"teacher {tr['teacher']['test_accuracy']:.3f} (majority-class "
                        f"{tr['gold']['majority_class_accuracy']:.3f}). Largest teacher drops: "
                        + ", ".join(f"{short(c)} {tr['teacher']['per_class_f1'][c] - tr['gold']['per_class_f1'][c]:+.3f}"
                                    for c in drops[:4]) + ".")
        out += summ + ["", "The full-track comparison mixes two things, fewer rows and different "
                       "labels. The matched-row version below (same 710 rows, RQ3) isolates the labels:", ""]
        out += self.embed("E2_rq3_per_class_f1")
        return out


# ------------------------------------------------------------ compute, cost

def compute_and_cost(results: Path, notes: List[str]) -> List[str]:
    import datetime as dt
    import statistics
    out = ["## 4. Compute and cost", ""]
    groups = defaultdict(list)
    for p in sorted(results.glob("*/metrics.json")):
        meta = json.loads(p.read_text(encoding="utf-8")).get("meta", {})
        if not meta.get("started"):
            notes.append(f"{p.parent.name}: no meta.started, left out of timing")
            continue
        t0 = dt.datetime.fromisoformat(meta["started"]).timestamp()
        t1 = p.stat().st_mtime
        label = meta.get("part") if meta.get("spec") == FINAL_SPEC else meta.get("schedule")
        groups[(meta.get("spec"), label)].append((t0, t1, meta.get("git_hash")))
    rows, total_n, total_span, rq2 = [], 0, 0.0, [0, 0.0]
    for (spec, label), v in sorted(groups.items(), key=lambda kv: min(x[0] for x in kv[1])):
        v.sort()
        durs = [b - a for a, b, _ in v]
        bad = sum(d < 0 or d > 600 for d in durs)
        if bad:
            notes.append(f"{spec} / {label}: {bad} run(s) whose metrics.json time is before its start or "
                         "over 10 min after it (file rewritten later?); their times are unreliable")
        # idle time between consecutive runs (a stopped and resumed sweep), and overlaps
        # (two processes writing the same sweep); `started` is whole seconds, so allow GAP_TOL
        ends = [b for _, b, _ in v]
        gaps = [v[i + 1][0] - max(ends[: i + 1]) for i in range(len(v) - 1)]
        idle = [g for g in gaps if g > GAP_TOL]
        overlap = sum(g < -GAP_TOL for g in gaps)
        if idle:
            notes.append(f"{spec} / {label}: {len(idle)} pause(s) between runs, {sum(idle):.0f} s in total "
                         f"(longest {max(idle):.0f} s), left out of its wall-clock")
        if overlap:
            notes.append(f"{spec} / {label}: {overlap} run(s) started before the previous one finished "
                         "(two processes on one sweep?)")
        span = v[-1][1] - v[0][0] - sum(idle)
        total_n += len(v)
        total_span += span
        if spec in ("PHASE6_7_SPEC v4", "RQ3_SPEC"):
            rq2[0] += len(v)
            rq2[1] += span
        rows.append([f"{spec} / {label}", len(v), ", ".join(f"`{h}`" for h in sorted({h for *_, h in v})),
                     dt.datetime.fromtimestamp(v[0][0]).date().isoformat(), f"{span:.0f}",
                     f"{min(durs):.1f} / {statistics.median(durs):.1f} / {max(durs):.1f}"])
    out += ["**Training runs** (every `results/*/metrics.json`). One laptop CPU, no GPU.", ""]
    out += md_table(["sweep", "runs", "code commit", "date", "wall-clock span (s)",
                     "per run min / median / max (s)"], rows)
    out += ["", f"Total: **{total_n} runs, {total_span:.0f} s ({total_span / 60:.1f} min) of wall-clock**. "
            f"Phase 7 + RQ3: {rq2[0]} runs in {rq2[1]:.0f} s.",
            "",
            "- Wall-clock only: CPU time was never recorded. Span = first run's `meta.started` to the last "
            f"run's metrics.json write, minus any pause of more than {GAP_TOL:.0f} s between consecutive runs "
            "(listed under anomalies), so it is the time the sweep spent running. Per-run times run from "
            "`meta.started` (whole seconds) to the metrics.json write, so each is accurate to about 1 s.",
            "- Not included: the one-time MiniLM feature extraction (`data/features/`), which was not timed.",
            "- The runs make no API calls; they train on cached labels.", ""]
    # API spend
    from labeling.label_corpus import TEACHERS
    spend, rows = 0.0, []
    for p in sorted((results / "teacher_caches").glob("*_train_summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        c = float(s["cost_estimate_usd"])
        spend += c
        rows.append([s["model"], f"relabel of {s['dialogues']} train dialogues ({s['reasoning_setting']})",
                     f"{s['tokens']['prompt']:,}", f"{s['tokens']['output_billed']:,}", f"${c:.4f}",
                     f"`{p.relative_to(results)}`"])
    use = defaultdict(lambda: [0, 0, 0])
    for p in sorted((results / "diagnostics" / "final_gate1").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        model = d.get("model") if isinstance(d, dict) else None
        tok = Counter()

        def walk(x):
            if isinstance(x, dict):
                if "usage" in x and isinstance(x["usage"], dict):
                    tok.update({k: v for k, v in x["usage"].items() if isinstance(v, (int, float))})
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(d)
        if model and tok.get("prompt_tokens"):
            u = use[model]
            u[0] += tok["prompt_tokens"]
            u[1] += tok.get("total_tokens", tok["prompt_tokens"] + tok.get("completion_tokens", 0)) - tok["prompt_tokens"]
            u[2] += 1
    for model, (pt, ot, nf) in sorted(use.items()):
        price = (TEACHERS.get(model) or {}).get("price")
        if price:
            c = pt * price["input"] / 1e6 + ot * price["output"] / 1e6
            spend += c
            cost = f"${c:.4f}"
        else:
            cost = "price not recorded"
        rows.append([model, f"Gate 1 probes and smoke tests ({nf} files)", f"{pt:,}", f"{ot:,}", cost,
                     "`diagnostics/final_gate1/`, priced with the labeller registry"])
    lite = sorted((REPO / "data" / "cache" / "teacher").rglob("*.json"))
    pv = Counter(json.loads(p.read_text(encoding="utf-8")).get("prompt_version") for p in lite)
    from labeling.label_corpus import PROMPT_VERSION
    rows.append(["gemini-2.5-flash-lite", "cached responses: " + ", ".join(
        f"{n} at prompt {k}" for k, n in sorted(pv.items(), key=lambda kv: str(kv[0])))
                 + f"; the frozen labels are prompt {PROMPT_VERSION}",
                 "—", "—", "**not recorded**", "the cache keeps raw text only; no token counts, no price "
                 "in the registry"])
    out += ["**API spend** (labelling only; the training runs cost nothing)", ""]
    out += md_table(["model", "what", "prompt tokens", "billed output tokens", "cost (USD)", "source"], rows)
    out += ["", f"Recorded total: **${spend:.2f}**. It leaves out Flash-Lite's original labelling (no usage "
            "kept) and any Gemini use outside this repo (Phase 0 prompt and AMI experiments, the Track A "
            "extractor). Billed output = total − prompt tokens, so thinking and reasoning are included.", "",
            f"Panel line these numbers support: *{rq2[0]} training runs (Phase 7 + RQ3) ran in "
            f"{rq2[1] / 60:.1f} minutes of wall-clock on one laptop CPU, with no API calls; the labelling "
            f"API spend we recorded is ${spend:.2f}.* \"Under a dollar\" for everything is not supported "
            "until Flash-Lite's labelling cost is known.", ""]
    return out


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
    out = ["## 5. Track A", ""]
    if root is None or not root.exists():
        out += ["**Not available.** The Track A sources are not in this repo, and no `--track-a DIR` "
                "was given" + (f" (`{root}` does not exist)" if root else "") + ". Nothing in sections 5 "
                "and 6 can be filled until these saved files are supplied:", ""]
        out += [f"- {x}" for x in TRACK_A_NEEDED] + ["", "## 6. Screenshots", "",
                                                    "**Not available**, for the same reason.", ""]
        return out
    gs = sorted(root.rglob("graph_stats_frozen.json"))
    out += ["### 5.1 Frozen graph stats", ""]
    out += ([f"`{gs[0].relative_to(root)}`, verbatim:", "", "```json",
             json.dumps(json.loads(gs[0].read_text(encoding="utf-8")), indent=2), "```", ""]
            if gs else ["**Not available.** No graph_stats_frozen.json under the given directory.", ""])
    out += ["### 5.2 to 5.6", "", "Not parsed by this script (the formats live in the Track A repo). "
            "Needed as saved files:", ""] + [f"- {x}" for x in TRACK_A_NEEDED[1:5]] + [""]
    out += ["## 6. Screenshots", ""]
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
    final = (R.tolerance() + R.flash() + R.correction() + R.worst() + R.equivalence()
             + R.scoring() + R.run_details())
    P = Phase7(R)
    later = P.section() + P.per_class() + compute_and_cost(results_dir, R.notes)
    body = final + R.anomalies() + later         # anomalies last: later sections add notes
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
           "- Sections: 1 final packet, 2 Phase 7 (RQ2), 3 per-class F1 under joint, 4 compute and "
           "cost, 5 Track A, 6 screenshots.",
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
