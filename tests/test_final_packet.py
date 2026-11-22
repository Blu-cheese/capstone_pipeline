"""
Tests for the final packet (FINAL_PACKET_SPEC §3 with the pre-Gate 1 and Gate 1
amendments). Run from capstone_pipeline:

    venv/bin/python tests/test_final_packet.py

Plain asserts and a tally, like the other suites. RULE (as test_conditions):
nothing here prints a metric from any condition. Runs made below go to temp
dirs and are checked for identity and structure only, so PREREG part B can be
written blind.

   1. existing outputs untouched: RQ3 label vectors bit-identical; the perm and
      rand helpers reproduce RQ3's saved draws; umix_282 = rand_I and tmix_282 =
      teacher_I per (task order, replicate); one RQ3 cell per regime rerun
      identical; Phase 7 and RQ3 tables byte-identical with final runs present
   2. mixing counts          3. nesting per (task order, replicate)
   4. teacher caches (Flash-Lite digest, Flash labels in the 37, reasoning
      setting, frozen row vector = cache)
   5. forward correction     6. single target       7. determinism and seeds
   8. statistics on toy literals                     9. run guard and parsers
  10. label-space bounds on a toy confusion matrix
  plus: RQ1 breakdown reproduces row_accounting.json; PREREG 21-29 scoring on a
  synthetic grid; Part B and fc run dirs; T19 reproduction runs.
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import continual.conditions as C
import continual.make_tables as MT
import labeling.label_corpus as L
from continual import config
from continual.features import build_features
from continual.final_stats import resolution, tost, mde
from continual.prereg_final import (
    parse_part_a, parse_scoring, prereg_final_ready, section, PART_B_HEADING, PLAN_KEYS)
from continual.regimes import ENTITY_COLS
from continual.run_all import run_joint, run_one, t19_check
from continual.student import forward_corrected_nll, train_joint, train_joint_balanced
from continual.task_split import load_split, class_index
from preprocessing.dialogre_parser import DIALOGRE_RELATIONS, load_dialogre
from tests.test_labeller import cache_digest, FLASH_LITE_CACHE_DIGEST

torch.use_deterministic_algorithms(True)
REPO = Path(__file__).resolve().parent.parent
SEEDS = config.SEEDS
FEATS = build_features(config.CORPUS)
CI = {s: class_index(load_split(s)) for s in SEEDS}
_passed, _failed = 0, 0


def check(name, cond, extra=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"PASS  {name}")
    else:
        _failed += 1
        print(f"FAIL  {name}" + (f"  -- {extra}" if extra else ""))


def tmp(prefix):
    return Path(tempfile.mkdtemp(prefix=prefix))


def draws():
    for s in SEEDS:
        for r in C.REPLICATES:
            yield s, r, s + 100 * r


# ------------------------------------------------------------------ 1

def test_1_existing_outputs():
    ok = True
    for track, seed, r in C.all_condition_keys():
        rows, y = C.train_rows(track, FEATS, CI[seed], C.draw_seed_for(track, seed, r))
        try:
            C.check_saved(track, seed, r, rows, y)
        except RuntimeError:
            ok = False
    check("1 RQ3 label vectors rebuild bit-identical (33 files)", ok)

    ok_p = ok_r = True
    for s, r, d in draws():
        I, g, t = C.rowset(FEATS, CI[s])
        ok_p &= C.load_condition("perm_I", s, r)["labels"] == C.perm_labels(g, t, d, 17).tolist()
        ok_r &= C.load_condition("rand_I", s, r)["labels"] == C.rand_labels(g, t, d, 17).tolist()
    check("1 perm_labels reproduces RQ3's saved perm_I on every draw", ok_p)
    check("1 rand_labels reproduces RQ3's saved rand_I on every draw", ok_r)

    ok_u = ok_t = True
    for s, r, d in draws():
        ok_u &= C.mix_labels("umix", 282, FEATS, CI[s], d).tolist() == C.load_condition("rand_I", s, r)["labels"]
        ok_t &= C.mix_labels("tmix", 282, FEATS, CI[s], d).tolist() == C.load_condition("teacher_I", s, 0)["labels"]
    check("1 umix_282 = rand_I bit for bit, every (task order, replicate)", ok_u)
    check("1 tmix_282 = teacher_I bit for bit, every (task order, replicate)", ok_t)
    check("1 n = 0 gives gold_I for both curves",
          all(C.mix_labels(k, 0, FEATS, CI[s], s).tolist() == C.load_condition("gold_I", s, 0)["labels"]
              for k in ("tmix", "umix") for s in SEEDS))

    rq3, h, _ = MT.select_rq3_runs(None)
    root = tmp("test_fp_rq3_")
    for regime in ("joint", "joint_balanced", "naive", "replay"):
        saved = rq3[("teacher_I", regime, 1234, 0)]
        out = run_one("teacher_I", regime, 1234, "primary", "test", results_root=root)
        new = json.loads((out / "metrics.json").read_text())
        same_m = {k: v for k, v in new.items() if k != "meta"} == \
                 {k: v for k, v in saved.m.items() if k != "meta"}
        P_new, P_old = np.load(out / "predictions.npz"), saved.P
        same_p = all(np.array_equal(P_new[k], P_old[k]) for k in P_old.files)
        check(f"1 RQ3 cell teacher_I/{regime}/1234 rerun: identical metrics and predictions "
              f"(saved at {h})", same_m and same_p)


def test_1_old_tables_unchanged():
    """Phase 7 and RQ3 tables rebuild byte-identical with final-packet runs present."""
    finals = [p for p in config.RESULTS_DIR.glob("*/metrics.json")
              if json.loads(p.read_text()).get("meta", {}).get("spec") == "FINAL_PACKET_SPEC"]
    out = tmp("test_fp_tables_")
    real_t, real_f = MT.TABLE_DIR, MT.FIG_DIR
    MT.TABLE_DIR, MT.FIG_DIR = out / "tables", out / "figures"
    try:
        MT.phase7(None, None)
        MT.rq3(None)
    finally:
        MT.TABLE_DIR, MT.FIG_DIR = real_t, real_f
    names = sorted(p.name for p in (out / "tables").iterdir())
    same = all((out / "tables" / n).read_bytes() == (real_t / n).read_bytes() for n in names)
    check(f"1 Phase 7 + RQ3 tables byte-identical ({len(names)} files) with "
          f"{len(finals)} final-packet runs in results/", same and len(names) > 0)


# ------------------------------------------------------------------ 2, 3

def test_2_3_mixing_and_nesting():
    ok_counts, ok_nest, ok_umix355 = True, True, True
    for s, r, d in draws():
        I, g, t = C.rowset(FEATS, CI[s])
        E = set(np.flatnonzero(t != g).tolist())
        yr = np.array(C.load_condition("rand_I", s, r)["labels"])
        F = set(np.flatnonzero(yr != g).tolist())
        prev_t, prev_u = set(), set()
        for n in C.TOL_LEVELS:
            yt = np.array(C.load_condition(f"tmix_{n}", s, r)["labels"])
            yu = np.array(C.load_condition(f"umix_{n}", s, r)["labels"])
            ct, cu = set(np.flatnonzero(yt != g).tolist()), set(np.flatnonzero(yu != g).tolist())
            ok_counts &= len(ct) == n and ct <= E and all(yt[i] == t[i] for i in ct)
            ok_counts &= len(cu) == n and cu <= F and all(yu[i] == yr[i] for i in cu)
            ok_nest &= prev_t <= ct and prev_u <= cu
            prev_t, prev_u = ct, cu
        ok_nest &= prev_t <= E and prev_u <= F
        y355 = np.array(C.load_condition("umix_355", s, r)["labels"])
        c355 = set(np.flatnonzero(y355 != g).tolist())
        ok_umix355 &= len(c355) == 355 and F <= c355 and all(y355[i] == yr[i] for i in F)
    check("2 tmix_n: exactly n changed rows, all teacher-error rows, each with its teacher label; "
          "umix_n: exactly n, all rand_I flips with rand_I's label (none keeps gold)", ok_counts)
    check("3 nesting per (task order, replicate): 71 ⊂ 142 ⊂ 213 ⊂ E (tmix) / ⊂ F (umix)", ok_nest)
    check("2 umix_355: 355 changed, contains all of rand_I's 282 with the same labels", ok_umix355)


# ------------------------------------------------------------------ 4

def test_4_teacher_caches():
    check("4 Flash-Lite cache byte-identical (recorded digest)",
          cache_digest(REPO / L.CACHE_DIR) == FLASH_LITE_CACHE_DIGEST)
    cfg = L.TEACHERS["gemini-3.8-flash"]
    units = load_dialogre("data/raw/dialogre/train.json", limit=400)
    out_of_set, n_items, settings = 0, 0, set()
    for u in units:
        e = L.read_cache(L.cache_key(u, "gemini-3.8-flash"), Path(cfg["cache_dir"]))
        items = json.loads(e["raw"])["labels"] if e and e.get("raw") else []
        n_items += len(items)
        out_of_set += sum(it["relation"] not in DIALOGRE_RELATIONS for it in items)
        settings.add(e.get("reasoning_setting"))
    check("4 gemini-3.8-flash cache: 400 entries, no label outside the 37", out_of_set == 0 and n_items > 0)
    check("4 every Flash cache entry records reasoning_setting thinking_level=low",
          settings == {"thinking_level=low"}, str(settings))
    from continual.teacher_labels import build, rows_path
    saved = json.loads(rows_path("flash").read_text())
    check("4 frozen Flash row vector equals a rebuild from the cache", build("flash")["labels"] == saved["labels"])
    check("4 gpt-oss has no cache yet (part A2 not committed)",
          not Path(L.TEACHERS["openai/gpt-oss-20b"]["cache_dir"]).exists())


# ------------------------------------------------------------------ 5

def test_5_forward_correction():
    torch.manual_seed(0)
    z = torch.randn(64, 17)
    y = torch.randint(0, 17, (64,))
    eye = torch.log(torch.eye(17)).expand(64, 17, 17)
    ce = torch.nn.functional.cross_entropy(z, y)
    check("5 T = I: corrected loss equals cross entropy to 1e-6",
          abs(float(forward_corrected_nll(z, y, eye)) - float(ce)) < 1e-6)

    ci = CI[1234]
    ev = __import__("continual.eval_sets", fromlist=["build_eval_sets"]).build_eval_sets(1234)
    rows, yt = C.train_rows("teacher_I", FEATS, ci)
    X = FEATS["X"][rows]
    ident = (np.eye(17)[None], np.zeros(len(yt), dtype=np.int64))
    for fn in (train_joint, train_joint_balanced):
        a, _ = fn(X, yt, ev["dev"]["X"], ev["dev"]["y"], 17, seed=1234, verbose=False)
        b, _ = fn(X, yt, ev["dev"]["X"], ev["dev"]["y"], 17, seed=1234, verbose=False, correction=ident)
        check(f"5 {fn.__name__} with T = I reproduces the uncorrected run bit for bit",
              all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict()))

    ok_sum, ok_ident = True, True
    for s in SEEDS:
        for tr in ("fc_S", "fc_S_relabel", "fc_oracle"):
            mats, ids = C.correction_for(tr, FEATS, CI[s], C.draw_seed_for(tr, s, 0))
            ok_sum &= np.allclose(mats.sum(axis=2), 1.0, atol=1e-12)
        I, g, t = C.rowset(FEATS, CI[s])
        S = C.s_positions(len(I), s + 7)
        mats, _ = C.correction_for("fc_S", FEATS, CI[s], s + 7)
        absent = [c for c in range(17) if c not in set(g[S].tolist())]
        ok_ident &= all(np.array_equal(mats[0][c], np.eye(17)[c]) for c in absent)
        ok_ident &= all(not np.array_equal(mats[0][c], np.eye(17)[c]) for c in set(g[S].tolist()))
    T = C.transition_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    lit = np.array([[1.1 / 2.3, 1.1 / 2.3, 0.1 / 2.3], [0.1 / 1.3, 1.1 / 1.3, 0.1 / 1.3], [0, 0, 1]])
    check("5 T-hat, T-hat-relabel and T* rows sum to 1", ok_sum)
    check("5 gold classes absent from S get identity rows, present ones don't", ok_ident)
    check("5 transition_matrix on a toy against hand-computed literals", np.allclose(T, lit))

    mats, ids = C.correction_for("fc_S_relabel", FEATS, CI[1234], 1241)
    I, g, t = C.rowset(FEATS, CI[1234])
    S = C.s_positions(len(I), 1241)
    log_T = torch.log(torch.as_tensor(mats, dtype=torch.float32))[torch.as_tensor(ids)]
    zz = torch.randn(len(I), 17)
    _, ylab = C.train_rows("fc_S_relabel", FEATS, CI[1234], 1241)
    yy = torch.as_tensor(ylab)
    Sm = torch.as_tensor(S)
    check("5 fc_S_relabel: S rows use the identity, loss there = cross entropy to 1e-6",
          set(np.flatnonzero(ids).tolist()) == set(S.tolist()) and
          abs(float(forward_corrected_nll(zz[Sm], yy[Sm], log_T[Sm]))
              - float(torch.nn.functional.cross_entropy(zz[Sm], yy[Sm]))) < 1e-6)
    _, yrel = C.train_rows("relabel_S", FEATS, CI[1234], 1241)
    check("5 relabel_S = teacher_I with the 71 S rows set to gold, = fc_S_relabel's labels",
          np.array_equal(yrel, ylab) and np.array_equal(yrel[S], g[S]) and
          np.array_equal(np.delete(yrel, S), np.delete(t, S)) and len(S) == 71)


# ------------------------------------------------------------------ 6

def test_6_single_target():
    ok_rand, ok_near = True, True
    for s, r, d in draws():
        I, g, _ = C.rowset(FEATS, CI[s])
        c = CI[s][C.BROAD_CLASS]
        for tr in ("single_rand", "single_near"):
            y = np.array(C.load_condition(tr, s, r if tr == "single_rand" else 0)["labels"])
            ch = np.flatnonzero(y != g)
            okk = len(ch) == 282 and (y[ch] == c).all() and (g[ch] != c).all()
            if tr == "single_rand":
                ok_rand &= okk
            else:
                ok_near &= okk
    check("6 single_rand: exactly 282 changed, all to other_family, none originally other_family", ok_rand)
    check("6 single_near: exactly 282 changed, all to other_family, none originally other_family", ok_near)
    check("6 ENTITY_SLICE is regimes.ENTITY_COLS", C.ENTITY_SLICE == ENTITY_COLS)
    I, g, _ = C.rowset(FEATS, CI[1234])
    c = CI[1234][C.BROAD_CLASS]
    Z = FEATS["X"][I][:, 384:1152].astype(np.float64)
    proto = Z[g == c].mean(axis=0)
    cand = []
    for p in range(len(I)):
        if g[p] != c:
            cos = float(Z[p] @ proto / (np.linalg.norm(Z[p]) * np.linalg.norm(proto)))
            cand.append((-cos, int(I[p]), p))
    brute = sorted(p for _, _, p in sorted(cand)[:282])
    y = np.array(C.load_condition("single_near", 1234, 0)["labels"])
    check("6 single_near's rows are the top 282 by cosine (brute-force sort, ties by row id)",
          sorted(np.flatnonzero(y != g).tolist()) == brute)


# ------------------------------------------------------------------ 7

def test_7_determinism_and_seeds():
    try:
        C.check_final(FEATS, lambda s: CI[s])
        ok = True
    except RuntimeError as e:
        ok, msg = False, str(e)
    check("7 every final-packet condition and Part B draw rebuilds identically", ok)
    lab = lambda tr, s, r: C.load_condition(tr, s, r)["labels"]
    differ = all(lab(tr, 1234, 0) != lab(tr, 1234, 1) and lab(tr, 1234, 0) != lab(tr, 1, 0)
                 for tr in ("tmix_71", "umix_142", "umix_355", "perm_I_flash", "rand_I_flash", "single_rand"))
    check("7 drawn tracks differ across replicates and task orders", differ)
    S = {s: C.load_condition("relabel_S", s, 0)["S_row_ids"] for s in SEEDS}
    check("7 S differs across task orders, is shared across replicates",
          len({tuple(v) for v in S.values()}) == 3 and
          C.condition_path("relabel_S", 1, 2) == C.condition_path("relabel_S", 1, 0))
    pb = {d: json.loads(C.partb_path("rand_I", d).read_text())["labels"] for d in C.PARTB_DRAWS}
    check("7 Part B draws all differ", len({tuple(v) for v in pb.values()}) == 10)
    partb_inits = {i for d in C.PARTB_DRAWS for i in C.partb_init_seeds(d)}
    partb_draws = set(C.PARTB_DRAWS)
    orders = set(SEEDS)
    rq3_seeds = {s + 100 * r for s in SEEDS for r in C.REPLICATES}       # draw = init seeds, RQ3 + packet
    s_seeds = {s + C.S_SEED_OFFSET for s in SEEDS}
    groups = [partb_inits, partb_draws, orders, rq3_seeds - orders, s_seeds]
    flat = [x for gp in groups for x in gp]
    check("7 no integer seed collides across Part B inits / Part B draws / task orders / "
          "RQ3+packet draws and inits / S seeds", len(flat) == len(set(flat)) and len(partb_inits) == 50)
    check("7 Part B init table matches the spec (d 1001 -> 20101..20105, d 1010 -> 21001..21005)",
          C.partb_init_seeds(1001) == (20101, 20102, 20103, 20104, 20105) and
          C.partb_init_seeds(1010) == (21001, 21002, 21003, 21004, 21005))


# ------------------------------------------------------------------ 8

def test_8_statistics():
    r = resolution([0.01, 0.03, -0.02, 0.04, 0.00])
    # hand: mean 0.012, sd sqrt(0.00228 / 4) = 0.0238747, se 0.0106771,
    # t(0.95, 4) = 2.131847 -> half 0.0227619; t(0.975, 4) + t(0.80, 4) = 2.776445 + 0.940965
    check("8 toy: mean, sd and 90% CI", abs(r["mean"] - 0.012) < 1e-9 and abs(r["sd"] - 0.0238747) < 1e-6
          and abs(r["ci90"][0] + 0.0107619) < 1e-6 and abs(r["ci90"][1] - 0.0347619) < 1e-6)
    check("8 toy: TOST inconclusive at 0.03, equivalent at 0.05",
          r["tost"][0.03] == "inconclusive" and r["tost"][0.05] == "equivalent")
    check("8 toy: one-sided bound L = -0.0107619, cost bound 0.0107619",
          abs(r["lower_bound_95"] + 0.0107619) < 1e-6 and abs(r["cost_bound"] - 0.0107619) < 1e-6)
    check("8 toy: MDE = 3.717410 * 0.0106771 = 0.039691", abs(r["mde"] - 0.039691) < 1e-5)
    r2 = resolution([0.10, 0.11, 0.09])     # half = 2.919986 * 0.01 / sqrt(3) = 0.016859
    check("8 not_equivalent at both margins when the CI is above +delta",
          r2["tost"] == {0.03: "not_equivalent", 0.05: "not_equivalent"} and
          abs(r2["ci90"][0] - 0.083141) < 1e-5 and r2["cost_bound"] == 0.0)
    r3 = resolution([0.001, -0.002, 0.000, 0.002, -0.001])   # half = 2.131847 * 0.0015811 / sqrt(5)
    check("8 equivalent at both margins for a tight CI around 0",
          r3["tost"] == {0.03: "equivalent", 0.05: "equivalent"} and abs(r3["cost_bound"] - 0.0015075) < 1e-6)
    check("8 tost boundary cases", tost(-0.02, 0.02, 0.03) == "equivalent" and
          tost(-0.04, -0.035, 0.03) == "not_equivalent" and tost(-0.04, 0.0, 0.03) == "inconclusive")
    check("8 mde scales with sd", abs(mde(0.02, 5) - 2 * mde(0.01, 5)) < 1e-12)


# ------------------------------------------------------------------ 9

BLOCK = """final-scoring:
  line21              = real_from 213 lower
  line22_curve        = umix
  line22_shape        = flat_until 213
  line22_tol_rate     = 0.30
  line23_tmix_from    = 142
  line23_umix         = never
  line24              = not_real
  line25_fc_S         = does_not
  line25_fc_S_relabel = beats
  line25_oracle_pct   = 50
  line26_near_gap     = 0.05
  line26_rand_gap     = 0.02
  line26_bal_pct      = 50
  line27_d03          = equivalent
  line27_d05          = equivalent
  line27_bound        = 0.01
  line27_mde          = 0.001
  line27_mde_tol      = 0.001
  line29              = higher
"""


def head_text():
    return subprocess.run(["git", "show", "HEAD:PREREG.md"], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout


def pre_b_text():
    """PREREG.md at HEAD with any part B (and what follows it) cut off: the guard tests must not
    depend on whether part B has been committed yet."""
    return head_text().split("\n" + PART_B_HEADING, 1)[0]


def with_b(block=BLOCK, extra=""):
    return pre_b_text() + "\n## Final packet, part B: runs (written 2026-11-21)\n\nText.\n\n" + block + extra


def test_9_guard_and_parsers():
    pa = parse_part_a(head_text())
    check("9 part A thresholds read from the committed text",
          pa == {"line18_ratio": 3.0, "line18_class": "per:other_family", "line19_lo": 0.2,
                 "line19_hi": 0.35, "line20_lo": 800, "line20_hi": 1100, "rows": 2018}, str(pa))
    broken = head_text().replace("count ratio of at least 3.0", "count ratio above 3.0")
    try:
        parse_part_a(broken)
        refused = False
    except ValueError:
        refused = True
    check("9 part A scoring refuses if the committed wording changes", refused)
    check("9 guard refuses without part B", not prereg_final_ready(pre_b_text())[0])
    check("9 guard accepts a complete part B", prereg_final_ready(with_b()) == (True, ""))
    check("9 guard refuses blanks", not prereg_final_ready(with_b(BLOCK.replace("0.30", "____")))[0])
    check("9 guard refuses YYYY-MM-DD", not prereg_final_ready(with_b().replace("2026-11-21", "YYYY-MM-DD"))[0])
    check("9 guard refuses a missing key", not prereg_final_ready(with_b(BLOCK.replace("  line29              = higher\n", "")))[0])
    for bad in ("line21              = real_from 100 lower", "line22_shape        = wobbly",
                "line22_tol_rate     = 0.25", "line24              = maybe",
                "line27_d03          = yes", "line26_near_gap     = big"):
        key = bad.split()[0]
        old = next(l for l in BLOCK.splitlines() if l.strip().startswith(key))
        check(f"9 guard refuses a malformed {key}", not prereg_final_ready(with_b(BLOCK.replace(old, "  " + bad)))[0])
    check("9 every plan's keys are in the block",
          all(prereg_final_ready(with_b(), plan=p)[0] for p in PLAN_KEYS))
    p = parse_scoring(section(with_b(), PART_B_HEADING))
    check("9 parsed values", p["line21"] == ("real_from", 213, "lower") and
          p["line22_shape"] == ("flat_until", 213) and p["line23_tmix_from"] == 142 and
          p["line23_umix"] is None and p["line25_oracle_pct"] == 50.0)
    b2 = "\n## Final packet, part B2: gpt-oss (written 2026-11-22)\n\nfinal-scoring-b2:\n  line24b = not_real\n"
    check("9 part B2 accepted when well formed", prereg_final_ready(with_b(extra=b2))[0])
    check("9 part B2 refused when malformed",
          not prereg_final_ready(with_b(extra=b2.replace("not_real", "dunno")))[0])
    # run_all refuses each final plan without part B. Checked in process, against PREREG text with
    # part B cut off and with every training entry point stubbed. Never launch the real sweep from a
    # test: the subprocess version of this check ran four full sweeps once part B reached HEAD (Nov 23).
    import continual.run_all as RA

    def never(*a, **k):
        raise AssertionError("a test reached a training entry point")
    saved = (RA.prereg_final_ready, RA.run_one, RA.run_joint, RA.completed_runs, sys.argv)
    RA.prereg_final_ready = lambda text=None, plan=None: prereg_final_ready(pre_b_text(), plan=plan)
    RA.run_one = RA.run_joint = RA.completed_runs = never
    try:
        for plan in ("tolerance", "flash", "common", "correction", "worstcase", "partb"):
            sys.argv = ["run_all", "--plan", plan]
            try:
                RA.main()
                msg = "main() returned without refusing"
            except SystemExit as e:
                msg = str(e.code)
            except AssertionError as e:
                msg = f"REACHED TRAINING: {e}"
            check(f"9 run_all --plan {plan} refuses without part B", msg.startswith("refusing to run"), msg)
    finally:
        RA.prereg_final_ready, RA.run_one, RA.run_joint, RA.completed_runs, sys.argv = saved


# ------------------------------------------------------------------ 10

def test_10_label_space_bounds():
    y = np.array([0, 0, 1, 1, 2])
    pred = np.array([0, 1, 1, 1, 0])
    b = MT.t19_bounds(y, pred, 3, n_drop=2, m=1)
    # hand: F1 = 0.5, 0.8, 0; lower terms 2/6, 4/7, 0; acc 3/7
    check("10 toy accuracy bound 3/7", abs(b["acc_full"] - 3 / 7) < 1e-12)
    check("10 toy macro-F1 upper (0.5 + 0.8) / 4 = 0.325", abs(b["macro_upper"] - 0.325) < 1e-12)
    check("10 toy macro-F1 lower (1/3 + 4/7) / 4 = 0.2261905", abs(b["macro_lower"] - 0.2261905) < 1e-7)
    groups = MT.label_space_groups(sorted(CI[1234], key=CI[1234].get))
    check("10 group (a) is the review's four classes",
          groups["a"] == ["gpe:visitors_of_place", "per:alumni", "per:client", "per:siblings"], str(groups["a"]))
    test = MT.dropped_test_rows()
    n_a = sum(test[c] for c in groups["a"])
    n_b = sum(test[c] for c in groups["b"])
    check("10 dropped test rows match Gate 1 (a 125, b 152, unanswerable 388)",
          (n_a, n_b, test["unanswerable"]) == (125, 152, 388), str((n_a, n_b, test["unanswerable"])))


# ----------------------------------------------------------------- extra

def test_rq1_reproduces_row_accounting():
    from continual.rq3_diagnostics import build_row_table, Space
    from continual.rq1 import breakdown
    table = build_row_table()
    b = breakdown([m["teacher"] for m in table["meta"]], [m["gold"] for m in table["meta"]], Space(table).names)
    saved = json.loads((config.RESULTS_DIR / "diagnostics" / "row_accounting.json").read_text())
    check("rq1 Flash-Lite breakdown reproduces row_accounting.json",
          b["label_space"] == saved["label_space"] and b["I"]["size"] == saved["I"]["size"] and
          round(b["I"]["epsilon"], 6) == saved["I"]["epsilon_I"] and
          b["agreement"]["all_rows"] == saved["agreement"]["all_2018_rows"] and
          b["lost_gold_rows"]["by_teacher_label"] == saved["tracks"]["gold_track"]["gold_only_by_teacher_label"]
          and b["teacher_track"]["correct"] == saved["agreement"]["teacher_track_879"]["agree"])


class Stub(MT.Final):
    """Synthetic grid: F(track, regime) + 0.001 r, shares by track, fake Part B runs."""

    def __init__(self, Fv, Sv, partb):
        self.Fv, self.Sv, self.partb = Fv, Sv, partb
        self.reps = [0, 1, 2]
        self.gold_share = {s: 0.024 for s in SEEDS}

    def has(self, tracks, regimes=("joint",)):
        return all((t, g) in self.Fv for t in tracks for g in regimes)

    def F(self, c, g, s, r):
        return self.Fv[(c, g)] + 0.001 * r

    def S(self, c, g, s, r):
        return self.Sv.get(c, 0.024)


def grid():
    Fv = {("gold_I", "joint"): 0.50, ("teacher_I", "joint"): 0.3872, ("rand_I", "joint"): 0.4436}
    for n in (71, 142, 213):
        Fv[(f"tmix_{n}", "joint")] = 0.50 - 0.0004 * n
        Fv[(f"umix_{n}", "joint")] = 0.50 - 0.0002 * n
    Fv[("umix_355", "joint")] = 0.429
    Fv.update({("teacher_I_flash", "joint"): 0.45, ("rand_I_flash", "joint"): 0.44,
               ("relabel_S", "joint"): 0.40, ("fc_S", "joint"): 0.39, ("fc_S_relabel", "joint"): 0.44,
               ("fc_oracle", "joint"): 0.3872 + 0.6 * (0.50 - 0.3872),
               ("single_near", "joint"): 0.30, ("single_near", "joint_balanced"): 0.40,
               ("single_rand", "joint"): 0.36, ("single_rand", "joint_balanced"): 0.38,
               ("flash_common", "joint"): 0.46, ("flashlite_common", "joint"): 0.40})
    Sv = {f"tmix_{n}": 0.024 * (1 + n / 100) for n in (71, 142, 213)}
    Sv["teacher_I"] = 0.024 * 3.82
    per_d = [0.004, 0.006, 0.005, 0.003, 0.007, 0.005, 0.004, 0.006, 0.005, 0.005]
    partb = {}
    for d, v in zip(C.PARTB_DRAWS, per_d):
        for i in C.partb_init_seeds(d):
            partb[("rand_I", "joint", d, i)] = SimpleNamespace(m={"final_macro_f1_all": 0.40})
            partb[("teacher_I", "joint", d, i)] = SimpleNamespace(m={"final_macro_f1_all": 0.40 + v})
    return Stub(Fv, Sv, partb)


def test_scoring_rules():
    G = grid()
    pred = parse_scoring(section(with_b(), PART_B_HEADING))
    out = {o["line"]: o["verdict"] for o in MT.score_final(G, pred, None)}
    check("score: every line holds on the grid it was built for",
          all(out[k] == "holds" for k in (21, 22, 23, 24, 25, 26, 27, 29)), str(out))
    check("score: 24b not scored without part B2", out["24b"] == "not scored")
    flips = {"line21              = real_from 213 lower": ("line21              = not_real", 21),
             "line22_shape        = flat_until 213": ("line22_shape        = linear", 22),
             "line22_tol_rate     = 0.30": ("line22_tol_rate     = 0.20", 22),
             "line23_tmix_from    = 142": ("line23_tmix_from    = 213", 23),
             "line23_umix         = never": ("line23_umix         = from 355", 23),
             "line24              = not_real": ("line24              = real_positive", 24),
             "line25_fc_S         = does_not": ("line25_fc_S         = beats", 25),
             "line25_oracle_pct   = 50": ("line25_oracle_pct   = 70", 25),
             "line26_near_gap     = 0.05": ("line26_near_gap     = 0.10", 26),
             "line26_bal_pct      = 50": ("line26_bal_pct      = 60", 26),
             "line27_d03          = equivalent": ("line27_d03          = inconclusive", 27),
             "line27_bound        = 0.01": ("line27_bound        = -0.01", 27),
             "line29              = higher": ("line29              = same", 29)}
    for old, (new, line) in flips.items():
        p = parse_scoring(section(with_b(BLOCK.replace(old, new)), PART_B_HEADING))
        v = {o["line"]: o["verdict"] for o in MT.score_final(G, p, None)}
        check(f"score: line {line} fails when '{new.split('=')[0].strip()}' is changed to "
              f"'{new.split('=')[1].strip()}'", v[line].startswith("fails"), v[line])
    check("score: a line with missing runs is 'not scored'",
          {o["line"]: o["verdict"] for o in MT.score_final(Stub({}, {}, {}), pred, None)}[21] == "not scored")


def test_partb_and_fc_run_dirs():
    root = tmp("test_fp_runs_")
    out = run_joint("rand_I", "joint", 1234, "test", results_root=root, partb=(1001, 20101))
    m = json.loads((out / "metrics.json").read_text())["meta"]
    cfg = json.loads((out / "config.json").read_text())
    P = np.load(out / "predictions.npz")
    saved = json.loads(C.partb_path("rand_I", 1001).read_text())
    check("partB run: explicit init 20101 and draw 1001 recorded, labels = the partB file",
          m["init_seed"] == 20101 and cfg["init_seed"] == 20101 and m["draw_seed"] == 1001 and
          m["spec"] == "FINAL_PACKET_SPEC" and m["part"] == "2.5B" and
          P["train_label"].tolist() == saved["labels"])
    out2 = run_joint("teacher_I", "joint", 1234, "test", results_root=root, partb=(1001, 20101))
    m2 = json.loads((out2 / "metrics.json").read_text())["meta"]
    check("partB teacher_I run: no draw, explicit init", m2["draw_seed"] is None and m2["init_seed"] == 20101)
    try:
        run_joint("rand_I", "joint", 1234, "test", results_root=root, partb=(1001, 1234))
        refused = False
    except AssertionError:
        refused = True
    check("partB refuses an init seed outside the table", refused)
    out3 = run_joint("fc_S_relabel", "joint_balanced", 1, "test", results_root=root, replicate=2)
    cfg3 = json.loads((out3 / "config.json").read_text())
    m3 = json.loads((out3 / "metrics.json").read_text())["meta"]
    saved3 = C.load_condition("fc_S_relabel", 1, 0)
    check("fc run dir: correction matrices recorded = saved, init 201, part 2.3",
          cfg3["forward_correction"]["matrices"] == saved3["correction"]["matrices"] and
          cfg3["init_seed"] == 201 and m3["part"] == "2.3" and m3["spec"] == "FINAL_PACKET_SPEC")
    try:
        run_one("fc_S", "replay", 1234, "primary", "test", results_root=root)
        refused = False
    except AssertionError:
        refused = True
    check("fc tracks refuse CL regimes", refused)


def test_t19_reproductions():
    runs = MT._t19_runs()
    if not runs:
        check("T19 reproduction runs present (6)", False, "none yet: run `run_all --plan t19`")
        return
    check("T19: six reproduction runs, all clean", len(runs) == 6)
    for (tr, s), run in sorted(runs.items()):
        check(f"T19 {tr}/{s}: matches joint_baseline_seed{s}.json exactly",
              t19_check(run.dir, tr, s) is None)


def fake_final():
    """Every final-packet and endpoint run as a synthetic Run, for the table builders."""
    rng = np.random.default_rng(0)
    infos = {s: MT.SplitInfo(s) for s in SEEDS}
    y = np.array(C.load_condition("gold_I", 1234, 0)["labels"])     # any 17-class vector
    gold = rng.integers(0, 17, 1144)
    tracks = (list(C.FINAL_TRACKS) + ["gold_I", "teacher_I", "rand_I", "perm_I"])
    runs = {}
    for t in tracks:
        regimes = C.FINAL_REGIMES.get(t, ("joint", "joint_balanced", "replay"))
        for g in regimes:
            for s in SEEDS:
                for r in C.REPLICATES:
                    pred = np.where(rng.random(1144) < 0.5, gold, rng.integers(0, 17, 1144))
                    m = {"final_macro_f1_all": float(rng.random()), "final_accuracy": float(rng.random()),
                         "observed_accuracy_after_task": [0.1, 0.2, float(rng.random())]}
                    runs[(t, g, s, r)] = SimpleNamespace(m=m, P={"test_pred": pred[None], "test_gold": gold},
                                                         dir=Path(f"fake_{t}_{g}_{s}_{r}"))
    partb = {(t, g, d, i): SimpleNamespace(m={"final_macro_f1_all": float(rng.random())})
             for t in C.PARTB_TRACKS for g in ("joint", "joint_balanced")
             for d in C.PARTB_DRAWS for i in C.partb_init_seeds(d)}
    return MT.Final(runs, partb, {}, infos)


def snapshot(*dirs):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest()
            for d in dirs if d.exists() for p in d.iterdir() if p.is_file()}


def test_tables_and_figures_build():
    Fn = fake_final()
    out = tmp("test_fp_final_tables_")
    real_t, real_f = MT.TABLE_DIR, MT.FIG_DIR
    before = snapshot(real_t, real_f)
    MT.TABLE_DIR, MT.FIG_DIR = out / "tables", out / "figures"
    try:
        built = MT.final_tables(Fn)
        MT.figure_F4(MT.final_part_a())
        pred = parse_scoring(section(with_b(), PART_B_HEADING))
        outc = MT.score_final(Fn, pred, None)
        br = MT.framing_final(Fn, outc, MT.final_part_a())
        MT.prereg_final_b(Fn, MT.final_part_a(), text=with_b())
        partial = MT.final_tables(MT.Final({k: v for k, v in Fn.runs.items() if not k[0].startswith("tmix")},
                                           {}, {}, Fn.infos))
    finally:
        MT.TABLE_DIR, MT.FIG_DIR = real_t, real_f
    check("tables: T14, T15, T15c, T16, T17, T18 Part B and F3 build from a full synthetic grid",
          built == ["T14", "T15", "T15c", "T16", "T17", "T18 Part B", "F3"], str(built))
    names = {p.name for p in (out / "tables").iterdir()}
    want = {f"{t}.{e}" for t in ("T14_tolerance", "T15_flash", "T15b_flash_comparisons", "T15c_common",
                                  "T15d_common_comparisons", "T16_correction", "T16b_correction_comparisons",
                                  "T17_worst_case", "T17b_worst_case_comparisons", "T18_resolution_partB",
                                  "prereg_outcomes_final") for e in ("md", "csv")}
    want.add("prereg_outcomes_final_framing.json")
    check("tables: every expected file written", want <= names, str(sorted(want - names)))
    check("figures: F3 and F4 written",
          {p.name for p in (out / "figures").iterdir()} >= {"F3_tolerance_curve.png", "F4_count_ratios.png"})
    check("scoring: every line 21-29 gets a verdict on the full grid",
          all(o["verdict"] != "not scored" for o in outc if o["line"] != "24b"))
    check("framing: branches computed on the full grid", len(br) >= 3, str(len(br)))
    check("tables: a missing part is skipped, not crashed", partial == ["T15", "T15c", "T16", "T17"], str(partial))
    test_report_numbers(out)
    after = snapshot(real_t, real_f)
    check("tables: nothing synthetic written to results/ (real tables and figures byte-identical)",
          after == before, str(sorted(str(p.name) for p in set(after) ^ set(before)
                                      | {p for p in after if p in before and after[p] != before[p]})))


def test_report_numbers(out: Path):
    """REPORT_NUMBERS.md from the synthetic tables above, and from nothing."""
    from continual import report_numbers as RN
    empty = tmp("test_fp_report_empty_")
    md = RN.build(out / "tables", out / "figures", out / "report" / "REPORT_NUMBERS.md", empty, prereg=with_b())
    figs = {p.name for p in (out / "report" / "report_figs").iterdir()}
    check("report: built from the synthetic tables; figures copied",
          {"F3_tolerance_curve.png", "F4_count_ratios.png"} <= figs, str(figs))
    sec = lambda h: md.split(h, 1)[1].split("\n### ", 1)[0]
    filled = {h: "Not available" not in sec(h) for h in
              ("### 1.1 T14", "### 1.2 T15", "### 1.3 T16", "### 1.4 T17", "### 1.6 PREREG")}
    check("report: tolerance, Flash, common rows, correction, worst case and scoring sections filled",
          all(filled.values()), str(filled))
    check("report: every task order and all three regimes appear in T14",
          all(f"{s} F1" in sec("### 1.1 T14") for s in SEEDS) and
          all(f"**{g}**" in sec("### 1.1 T14") for g in ("joint", "joint_balanced", "replay")))
    check("report: Part B equivalence table present, Part A missing (no RQ3 table here)",
          "**Part B**" in md and "T18_resolution_partB.csv` is missing" not in md and
          "T18_resolution_partA.csv` is missing" in md)
    check("report: scoring lists 21 to 29 with HELD/FAILED words and framing branches",
          all(f"| {n} |" in sec("### 1.6 PREREG") for n in (21, 22, 23, 25, 26, 27, 28, 29)) and
          "Framing-map branches" in md and "| holds |" not in md)
    check("report: no nan, and no cross-order mean in any table", not re.search(r"\bnan\b", md, re.I)
          and "mean over" not in md.lower())
    real = tmp("test_fp_report_real_")
    mdr = RN.build(MT.TABLE_DIR, MT.FIG_DIR, real / "REPORT_NUMBERS.md", config.RESULTS_DIR)
    secr = lambda h: mdr.split(h, 1)[1].split("\n## ", 1)[0]
    check("report on the saved Phase 7 / RQ3 files: T1, T1b, T2, T4 pivots, T5a/b, T6 embedded",
          all(k in secr("## 2. Phase 7") for k in ("`T1_main`", "`T1b_accuracy`", "`T2_observed_accuracy`",
                                                  "Analogous pairs", "confusable classes",
                                                  "`T5a_buffer_purity`", "`T5b_broad_class_share`",
                                                  "`T6_fixed_schedule`"))
          and "Not available" not in secr("## 2. Phase 7"))
    check("report: per-class joint table has all 17 classes and three task orders",
          secr("## 3. Per-class").count("\n| ") >= 18 + 18 and "Order 2: macro-F1 gold 0.484" in mdr)
    check("report: compute section counts the 198 Phase 7 + RQ3 runs; Flash relabel cost from its summary",
          "Phase 7 + RQ3: 198 runs" in mdr and "$0.5814" in mdr and "**not recorded**" in mdr)
    check("report: nothing written into results/ by a report built elsewhere",
          not (config.RESULTS_DIR / "report_figs" / "never").exists() and not re.search(r"\bnan\b", mdr, re.I))
    md0 = RN.build(empty / "none", empty / "none", empty / "REPORT_NUMBERS.md", empty,
                   prereg="## Final packet, part A: x\n")
    check("report: with no tables, each final-packet section says what is missing and why",
          md0.count("**Not available.**") >= 8 and "PREREG part B is not committed" in md0
          and "Track A sources are not in this repo" in md0)


if __name__ == "__main__":
    test_1_existing_outputs()
    test_1_old_tables_unchanged()
    test_2_3_mixing_and_nesting()
    test_4_teacher_caches()
    test_5_forward_correction()
    test_6_single_target()
    test_7_determinism_and_seeds()
    test_8_statistics()
    test_9_guard_and_parsers()
    test_10_label_space_bounds()
    test_rq1_reproduces_row_accounting()
    test_scoring_rules()
    test_partb_and_fc_run_dirs()
    test_t19_reproductions()
    test_tables_and_figures_build()
    print(f"\n{_passed} passed, {_failed} failed")
    sys.exit(1 if _failed else 0)
