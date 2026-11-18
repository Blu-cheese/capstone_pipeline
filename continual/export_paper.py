"""
Exports for the paper draft (EXPORT_FOR_PAPER.md v0.2), added Nov 6, 2026.

Read-only on results: saved run files, the labelled corpus, the teacher cache
and source files. No training, no API calls, and no change to any run, table
or PREREG. Writes results/exports/:

  pred_share.csv     share of the 1,144 test predictions per class, final model
  rq3_summary.csv    all 162 RQ3 runs: final 17-class macro-F1, accuracy, other_family share
  cl_summary.csv     Phase 7 primary (naive/replay/fkd) and fixed (replay/fkd/kd)
  label_counts.csv   gold vs teacher label counts on the 2,018 single-label rows
  config.json        student and teacher settings, each quoted with file:line
  buffer_purity.csv  EXPLORATORY, not preregistered: replay memory purity per class, r0
  README.md          what each file is and where it comes from

Every recomputed number is asserted against the value the run stored. The
spec's sanity checks run before anything is written; a mismatch stops the
export.

    venv/bin/python -m continual.export_paper [--hash-rq3 504fb3e]
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from continual import config
from continual.conditions import RQ3_REGIMES, RQ3_TRACKS, REPLICATES
from continual.make_tables import (
    FIXED, PRIMARY, SEEDS, TRACKS, broad_class, select_rq3_runs, select_runs,
)
from continual.rq3_extra import buffer_purity
from continual.student import accuracy, macro_f1
from continual.task_split import class_index, load_split

REPO = Path(__file__).resolve().parent.parent
OUT = config.RESULTS_DIR / "exports"
BROAD = "per:other_family"
N_TEST = 1144
EXPLORATORY = "exploratory, not preregistered"
PRED_SHARE_REGIMES = ("joint", "joint_balanced", "replay")
TEACHER_MODEL = "gemini-2.5-flash-lite"


def write_csv(name: str, header: List[str], rows: List[Dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def r6(v: float) -> float:
    return round(float(v), 6)


def final_scores(run, names: List[str]) -> Dict:
    """Final model over all 17 classes, recomputed and checked against the run's own record."""
    P, m = run.P, run.m
    assert [str(x) for x in P["class_names"]] == names, run.dir
    y, pred = P["test_gold"], P["test_pred"][-1]
    assert len(y) == N_TEST, run.dir
    mf, _ = macro_f1(y, pred, len(names))
    acc = accuracy(y, pred)
    assert abs(mf - m["final_macro_f1_all"]) < 1e-6, (run.dir, mf, m["final_macro_f1_all"])
    stored_acc = m["final_accuracy"] if "final_accuracy" in m else m["observed_accuracy_after_task"][-1]
    assert abs(acc - stored_acc) < 1e-6, (run.dir, acc, stored_acc)
    counts = np.bincount(pred, minlength=len(names))
    return {"macro_f1": mf, "acc": acc, "shares": counts / len(y)}


# ------------------------------------------------------------ sources

def src(path: str, pattern: str) -> Dict:
    """file:line and the line text for the first line matching `pattern` (a regex)."""
    for i, line in enumerate((REPO / path).read_text(encoding="utf-8").splitlines(), 1):
        if re.search(pattern, line):
            return {"source": f"{path}:{i}", "line": line.strip()}
    raise SystemExit(f"export_paper: {pattern!r} not found in {path}")


def teacher_rows_from_cache() -> Dict:
    """
    Rebuild data/labeled/dialogre_train.json from the teacher cache alone,
    keyed on TEACHER_MODEL and the current PROMPT_VERSION, the way
    label_corpus() builds it (no API calls). An exact match shows which model
    and prompt produced the labels the student trains on.
    """
    from labeling import label_corpus as LC
    from preprocessing.dialogre_parser import load_dialogre
    units = load_dialogre("data/raw/dialogre/train.json", limit=400)
    rebuilt, missing = [], 0
    for u in units:
        entry = LC.read_cache(LC.cache_key(u, TEACHER_MODEL))
        if entry is None:
            missing += 1
            continue
        assert entry.get("model") == TEACHER_MODEL and entry.get("prompt_version") == LC.PROMPT_VERSION
        labels = LC.parse_labels(entry["raw"], len(u.pairs))
        for i, p in enumerate(u.pairs):
            if labels.get(i) is None or p.is_multilabel:
                continue
            rebuilt.append((u.dialogue_id, p.x, p.y, labels[i], p.gold))
    saved = json.loads((REPO / "data/labeled/dialogre_train.json").read_text(encoding="utf-8"))
    saved_t = [(r["dialogue_id"], r["subject"], r["object"], r["relation"], r["gold_relation"])
               for r in saved]
    cache_models = Counter()
    for p in (REPO / LC.CACHE_DIR).glob("*/*.json"):
        e = json.loads(p.read_text(encoding="utf-8"))
        cache_models[(e.get("model"), e.get("prompt_version"))] += 1
    return {"dialogues": len(units), "cache_missing": missing, "rows_rebuilt": len(rebuilt),
            "rows_saved": len(saved), "exact_match": rebuilt == saved_t,
            "prompt_version": LC.PROMPT_VERSION,
            "cache_entries": {f"{m} / prompt {v}": n for (m, v), n in sorted(cache_models.items())},
            "saved_rows": saved}


# ------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description="Exports for the paper draft (saved files only)")
    ap.add_argument("--hash-rq3", default=None)
    ap.add_argument("--hash-primary", default=None)
    ap.add_argument("--hash-fixed", default=None)
    args = ap.parse_args()

    names = list(class_index(load_split(SEEDS[0])))
    assert len(names) == 17 and BROAD in names
    for s in SEEDS:   # the head order is the same on every seed (sorted kept relations)
        assert list(class_index(load_split(s))) == names
    k_broad = names.index(BROAD)

    rq3, h_rq3, reps = select_rq3_runs(args.hash_rq3)
    assert rq3 is not None and reps == list(REPLICATES) and len(rq3) == 162, (h_rq3, reps, len(rq3) if rq3 else 0)
    P, h_p = select_runs("primary", PRIMARY, args.hash_primary)
    Fx, h_f = select_runs("fixed", FIXED, args.hash_fixed)

    # one test set for every run
    ref = next(iter(rq3.values())).P
    for run in list(rq3.values()) + list(P.values()) + list(Fx.values()):
        assert np.array_equal(run.P["test_gold"], ref["test_gold"])
        assert np.array_equal(run.P["test_id"], ref["test_id"])
    gold_share = np.bincount(ref["test_gold"], minlength=17) / N_TEST

    # ---------------------------------------------------- rq3_summary + pred_share
    rq3_rows, share_rows, sc = [], [], {}
    for c in RQ3_TRACKS:
        for g in RQ3_REGIMES[c]:
            for s in SEEDS:
                for r in reps:
                    run = rq3[(c, g, s, r)]
                    assert (run.meta["track"], run.meta["regime"], run.meta["seed"],
                            run.meta["replicate"]) == (c, g, s, r)
                    fs = final_scores(run, names)
                    sc[(c, g, s, r)] = fs
                    rq3_rows.append({"condition": c, "regime": g, "seed": s, "replicate": r,
                                     "final17_macro_f1": r6(fs["macro_f1"]),
                                     "final17_acc": r6(fs["acc"]),
                                     "other_family_share": r6(fs["shares"][k_broad])})
                    if g in PRED_SHARE_REGIMES:
                        share_rows += [{"condition": c, "regime": g, "seed": s, "replicate": r,
                                        "class": n, "share": r6(fs["shares"][k])}
                                       for k, n in enumerate(names)]
    for tr in TRACKS:
        for g in ("replay", "fkd"):
            for s in SEEDS:
                fs = final_scores(P[(tr, g, s)], names)
                share_rows += [{"condition": tr, "regime": g, "seed": s, "replicate": 0,
                                "class": n, "share": r6(fs["shares"][k])}
                               for k, n in enumerate(names)]
    share_rows += [{"condition": "gold_test", "regime": "none", "seed": 0, "replicate": 0,
                    "class": n, "share": r6(gold_share[k])} for k, n in enumerate(names)]

    # ---------------------------------------------------- cl_summary
    cl_rows = []
    for sched, runs, regimes in (("primary", P, PRIMARY), ("fixed", Fx, FIXED)):
        for tr in TRACKS:
            for g in regimes:
                for s in SEEDS:
                    run = runs[(tr, g, s)]
                    fs = final_scores(run, names)
                    m = run.m
                    cl_rows.append({"track": tr, "schedule": sched, "regime": g, "seed": s,
                                    "ACC_f1": m["ACC_f1"], "BWT_f1": m["BWT_f1"],
                                    "final17_macro_f1": r6(fs["macro_f1"]),
                                    "final17_acc": r6(fs["acc"]),
                                    "mean_forgetting_nondegenerate":
                                        m["mean_forgetting_nondegenerate_f1"]})

    # ---------------------------------------------------- label_counts
    cache = teacher_rows_from_cache()
    rows = cache.pop("saved_rows")
    assert len(rows) == 2018
    gc = Counter(r["gold_relation"] for r in rows)
    tc = Counter(r["relation"] for r in rows)
    from continual.features import build_features
    from preprocessing.dialogre_parser import DIALOGRE_RELATIONS
    feats = build_features(config.CORPUS)   # cached feature file: the rows every run trains on
    assert Counter(DIALOGRE_RELATIONS[i] for i in feats["y_gold"].tolist()) == gc
    assert Counter(DIALOGRE_RELATIONS[i] for i in feats["y_teacher"].tolist()) == tc
    labels = sorted(set(gc) | set(tc), key=lambda n: (-gc[n], -tc[n], n))
    label_rows = [{"label": n, "gold_count": gc[n], "teacher_count": tc[n]} for n in labels]
    t5_broad, t5_counts = broad_class()

    # ---------------------------------------------------- buffer purity (exploratory)
    m_mem = config.REPLAY_MEMORY_PER_RELATION
    bp_rows = []
    for c in ("teacher_I", "perm_I", "rand_I"):
        for s in SEEDS:
            pur = buffer_purity(rq3[(c, "replay", s, 0)], m_mem)
            for n in names:
                if n not in pur:
                    continue
                bad, mem, n_class, _ = pur[n]
                bp_rows.append({"condition": c, "seed": s, "replicate": 0, "class": n,
                                "class_train_rows": n_class, "memory_size": mem,
                                "impure_memory_rows": bad, "impure_fraction": r6(bad / mem),
                                "thin": n_class < 15, "status": EXPLORATORY})

    # ---------------------------------------------------- sanity checks (spec), before writing
    ok = True
    print("sanity 1: other_family share, teacher_I joint r0 (expect 0.141 / 0.142 / 0.194), "
          "gold_test (expect 0.0236)")
    got = [sc[("teacher_I", "joint", s, 0)]["shares"][k_broad] for s in SEEDS]
    print("  teacher_I joint r0: " + " / ".join(f"{v:.3f}" for v in got)
          + f"   gold_test: {gold_share[k_broad]:.4f} ({int(round(gold_share[k_broad] * N_TEST))}/{N_TEST})")
    ok &= [f"{v:.3f}" for v in got] == ["0.141", "0.142", "0.194"]
    ok &= f"{gold_share[k_broad]:.4f}" == "0.0236"

    print("sanity 2: primary replay ACC_f1 (expect gold 0.48 / 0.50 / 0.47, teacher 0.37 / 0.44 / 0.32)")
    expect = {"gold": ["0.48", "0.50", "0.47"], "teacher": ["0.37", "0.44", "0.32"]}
    for tr in TRACKS:
        v = [P[(tr, "replay", s)].m["ACC_f1"] for s in SEEDS]
        print(f"  {tr}: " + " / ".join(f"{x:.2f}" for x in v) + "   (" + " / ".join(f"{x:.3f}" for x in v) + ")")
        ok &= [f"{x:.2f}" for x in v] == expect[tr]

    print("sanity 3: per:other_family label counts (expect gold 26 / teacher 144, the T5 counts)")
    print(f"  2,018 single-label rows (label_counts.csv): gold {gc[BROAD]} / teacher {tc[BROAD]}")
    print(f"  T5 (make_tables.broad_class, same 2,018-row feature file): gold {t5_counts[BROAD][1]} / "
          f"teacher {t5_counts[BROAD][0]}, broad class {t5_broad}")
    ok &= (gc[BROAD], tc[BROAD]) == (26, 144) == (t5_counts[BROAD][1], t5_counts[BROAD][0])
    ok &= t5_broad == BROAD
    print(f"teacher cache rebuild: {cache}")
    ok &= cache["exact_match"] and cache["cache_missing"] == 0
    if not ok:
        raise SystemExit("export_paper: a sanity check failed; nothing written")

    # ---------------------------------------------------- config.json
    cfg = {
        "_generated_by": "continual/export_paper.py from source files; line numbers at the commit "
                         "that added this file",
        "student": {
            "architecture": {"value": "Linear(1152 -> 256) -> ReLU -> Dropout(0.2) -> Linear(256 -> 17)",
                             **src("continual/student.py", r"self\.net = nn\.Sequential")},
            "layers": "two linear layers, one hidden layer",
            "hidden_size": {"value": config.HIDDEN_DIM, **src("continual/config.py", r"^HIDDEN_DIM")},
            "activation": {"value": "ReLU", **src("continual/student.py", r"nn\.ReLU\(\)")},
            "dropout": {"value": config.DROPOUT, **src("continual/config.py", r"^DROPOUT")},
            "optimiser": {"value": "Adam (torch.optim.Adam), fresh per task and per replay stage",
                          "sources": [src(f, r"torch\.optim\.Adam")["source"] for f in
                                      ("continual/harness.py", "continual/regimes.py",
                                       "continual/student.py")]},
            "learning_rate": {"value": config.LEARNING_RATE, **src("continual/config.py", r"^LEARNING_RATE")},
            "weight_decay": {"value": config.WEIGHT_DECAY, **src("continual/config.py", r"^WEIGHT_DECAY")},
            "loss": {"value": "cross-entropy (nn.CrossEntropyLoss)",
                     **src("continual/student.py", r"nn\.CrossEntropyLoss\(\)")},
            "batch_size": {"value": config.BATCH_SIZE, **src("continual/config.py", r"^BATCH_SIZE")},
            "max_epochs": {"value": config.MAX_EPOCHS_PER_TASK,
                           **src("continual/config.py", r"^MAX_EPOCHS_PER_TASK"),
                           "note": "joint_baseline_seed1234.json records 60: it ran before the "
                                   "60 -> 120 raise and early-stopped at epoch 33 (teacher) and 27 "
                                   "(gold), so the cap did not bind"},
            "early_stopping_patience": {"value": config.EARLY_STOPPING_PATIENCE,
                                        **src("continual/config.py", r"^EARLY_STOPPING_PATIENCE")},
        },
        "teacher": {
            "model_id": {"value": TEACHER_MODEL, **src("extractors/llm_extractor.py", r"^DEFAULT_MODEL"),
                         "selected_at": src("labeling/label_corpus.py", r"model = model or os\.getenv")["source"],
                         "verified": f"data/labeled/dialogre_train.json ({cache['rows_saved']} rows) is "
                                     f"rebuilt exactly from the teacher cache keyed on this model and "
                                     f"prompt {cache['prompt_version']}; cache entries: "
                                     f"{cache['cache_entries']}"},
            "endpoint": {"value": "Gemini's OpenAI-compatible chat completions "
                                  "(https://generativelanguage.googleapis.com/v1beta/openai)",
                         **src("extractors/llm_extractor.py", r"^GEMINI_BASE")},
            "temperature": {"value": 0.0, **src("labeling/label_corpus.py", r'"temperature"')},
            "top_p": {"value": None, "note": "not set; the request body has model, messages, "
                                             "temperature, max_tokens and response_format only",
                      "source": src("labeling/label_corpus.py", r"body = json\.dumps")["source"]},
            "max_tokens": {"value": 2000, **src("labeling/label_corpus.py", r'"max_tokens"')},
            "one_call_per_dialogue": {"value": True,
                                      **src("labeling/label_corpus.py", r"One API call per DIALOGUE"),
                                      "call_site": src("labeling/label_corpus.py",
                                                       r"entry = request_dialogue\(")["source"]},
            "schema_mechanism": {
                "value": "response_format {type: json_schema, json_schema: {name: relation_labels, "
                         "strict: true, schema: LABEL_SCHEMA}}; LABEL_SCHEMA is an object with an "
                         "array 'labels' of {index: integer, relation: string with enum = "
                         "DIALOGRE_RELATIONS}, additionalProperties false",
                **src("labeling/label_corpus.py", r'"type": "json_schema"'),
                "schema_source": src("labeling/label_corpus.py", r"^LABEL_SCHEMA")["source"],
                "enum_source": src("labeling/label_corpus.py", r'"enum": DIALOGRE_RELATIONS')["source"]},
            "enum_size": {"value": len(DIALOGRE_RELATIONS),
                          "note": "all 37 DialogRE relation strings including unanswerable, not the "
                                  "17 kept classes",
                          **src("preprocessing/dialogre_parser.py", r"^DIALOGRE_RELATIONS = \[")},
            "prompt_version": {"value": cache["prompt_version"],
                               **src("labeling/label_corpus.py", r"^PROMPT_VERSION")},
            "confidence_field": {"value": None,
                                 "note": "the DialogRE label schema has no confidence field; the "
                                         "teacher returns index and relation only"},
        },
    }

    # ---------------------------------------------------- write
    write_csv("pred_share.csv", ["condition", "regime", "seed", "replicate", "class", "share"], share_rows)
    write_csv("rq3_summary.csv", ["condition", "regime", "seed", "replicate", "final17_macro_f1",
                                  "final17_acc", "other_family_share"], rq3_rows)
    write_csv("cl_summary.csv", ["track", "schedule", "regime", "seed", "ACC_f1", "BWT_f1",
                                 "final17_macro_f1", "final17_acc", "mean_forgetting_nondegenerate"], cl_rows)
    write_csv("label_counts.csv", ["label", "gold_count", "teacher_count"], label_rows)
    write_csv("buffer_purity.csv", ["condition", "seed", "replicate", "class", "class_train_rows",
                                    "memory_size", "impure_memory_rows", "impure_fraction", "thin",
                                    "status"], bp_rows)
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text(README.format(
        h_rq3=h_rq3, h_p=h_p, h_f=h_f, n_share=len(share_rows), n_rq3=len(rq3_rows),
        n_cl=len(cl_rows), n_lab=len(label_rows), n_bp=len(bp_rows),
        n_out=sum(n not in names for n in labels)), encoding="utf-8")
    print(f"export_paper: wrote {OUT}/ (RQ3 {h_rq3}, primary {h_p}, fixed {h_f})")


README = """# Exports for the paper draft

Generated by `continual/export_paper.py` from saved files only (no training, no
API calls). Do not edit by hand. Sources: RQ3 runs at `{h_rq3}`, Phase 7 primary
runs at `{h_p}`, fixed-schedule runs at `{h_f}`, selected by `metrics.json` meta
exactly as `make_tables` selects them. Every recomputed macro-F1 and accuracy
is asserted against the value the run stored.

| file | rows | what |
|---|---|---|
| `pred_share.csv` | {n_share} | share of the 1,144 test predictions per class, final model. RQ3: 5 conditions × joint / joint_balanced / replay (gold_sub has no joint_balanced) × 3 seeds × 3 replicates. Phase 7: gold / teacher × replay / fkd, primary, replicate 0. `gold_test` = gold test label distribution |
| `rq3_summary.csv` | {n_rq3} | all RQ3 runs, final model over all 17 classes (the T3 definition; for naive and replay this is not ACC_f1) |
| `cl_summary.csv` | {n_cl} | Phase 7: primary naive / replay / fkd, fixed replay / fkd / kd. `mean_forgetting_nondegenerate` is on the macro-F1 R matrix (negative = forgetting) |
| `label_counts.csv` | {n_lab} | gold and teacher counts on the 2,018 single-label rows, every label in either column ({n_out} outside the 17 kept classes) |
| `config.json` | | student and teacher settings, each with file:line |
| `buffer_purity.csv` | {n_bp} | **exploratory, not preregistered.** Replay memory per class, teacher_I / perm_I / rand_I, r0: memory size and the rows whose training label ≠ gold. `thin` = fewer than 15 training rows with that label |

Not exported: full-track (gold, teacher) **joint** rows of `pred_share.csv`.
Joint baseline predictions were never saved (`joint_baseline_seed*.json` keeps
metrics only). Their other_family share alone (teacher 0.185 / 0.205 / 0.135,
gold 0.006 / 0.007 / 0.007) is in `results/diagnostics/broad_class_check.json`,
from a recompute that reproduced the saved baselines exactly.
"""


if __name__ == "__main__":
    main()
