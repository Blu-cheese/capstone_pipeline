"""
Extra teachers' labels on the frozen feature rows (FINAL_PACKET_SPEC §1.3 item 1, §2.2).

The feature matrix has no row keys: its 2,018 rows follow
data/labeled/dialogre_train.json, which Flash-Lite's labelling shaped (2,144 pairs
- 103 multi-label - 23 pairs Flash-Lite left unlabelled). A new teacher's labels
are joined onto those rows by (dialogue_id, pair_index), read from the teacher's
own cache, and cross-checked against its labelled file by (dialogue_id, subject,
object). A row the teacher didn't label (a dialogue that failed all 3 attempts,
or a pair missing from its answer) gets -1 and leaves every rowset, like an
abstention.

The 23 pairs Flash-Lite never labelled have no features, so they are in no
rowset of any teacher; their labels are reported separately.

    venv/bin/python -m continual.teacher_labels            # write the frozen vector(s)
    venv/bin/python -m continual.teacher_labels --check    # verify against the cache

Writes results/conditions/teacher_rows_{name}.json. That file, committed, is
what conditions.train_rows reads; the cache is only needed to rebuild it.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from continual import config
from preprocessing.dialogre_parser import DIALOGRE_RELATIONS

# name used in track names -> labeller model id
EXTRA_TEACHERS = {"flash": "gemini-3.8-flash"}
N_ROWS = 2018
_CACHE: Dict[str, np.ndarray] = {}


def rows_path(name: str) -> Path:
    return config.RESULTS_DIR / "conditions" / f"teacher_rows_{name}.json"


def _sha(vec: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(vec, dtype=np.int64).tobytes()).hexdigest()[:16]


def build(name: str) -> Dict:
    """Join the teacher's cached labels onto the 2,018 rows. Reads caches, writes nothing."""
    import labeling.label_corpus as L
    from continual.rq3_diagnostics import build_row_table, TRAIN_JSON, N_TEACHER_DIALOGUES
    from preprocessing.dialogre_parser import load_dialogre

    model = EXTRA_TEACHERS[name]
    cfg = L.TEACHERS[model]
    cache_dir = Path(cfg["cache_dir"])
    table = build_row_table()                       # asserts the frozen 2,018-row path
    meta = table["meta"]
    assert len(meta) == N_ROWS
    units = load_dialogre(str(TRAIN_JSON), limit=N_TEACHER_DIALOGUES)

    by_pair: Dict = {}                              # (dialogue_id, pair_index) -> label or None
    failed: List[str] = []
    for u in units:
        e = L.read_cache(L.cache_key(u, model), cache_dir)
        if e is None:
            raise RuntimeError(f"{model}: cache miss for {u.dialogue_id}; relabel first")
        if e.get("status", "ok") != "ok":
            failed.append(u.dialogue_id)
            labels = {}
        else:
            labels = L.parse_labels(e["raw"], len(u.pairs))
        for i in range(len(u.pairs)):
            by_pair[(u.dialogue_id, i)] = labels.get(i)

    vec = np.array([DIALOGRE_RELATIONS.index(by_pair[(m["dialogue_id"], m["pair_index"])])
                    if by_pair[(m["dialogue_id"], m["pair_index"])] else -1 for m in meta],
                   dtype=np.int64)

    # cross-check against the labeller's own output file
    out_file = L.OUTPUT_DIR / L.teacher_slug(model) / "dialogre_train.json"
    rows = json.loads(out_file.read_text(encoding="utf-8"))
    keyed = {}
    for r in rows:
        k = (r["dialogue_id"], r["subject"], r["object"])
        assert k not in keyed, f"duplicate key {k} in {out_file}"
        keyed[k] = r["relation"]
    for m, v in zip(meta, vec):
        k = (m["dialogue_id"], m["subject"], m["object"])
        assert keyed.get(k) == (DIALOGRE_RELATIONS[v] if v >= 0 else None), k

    skipped = [{"dialogue_id": u["dialogue_id"], "pair_index": u["pair_index"],
                "n_pairs": u["n_pairs"], "gold": u["gold"][0],
                name: by_pair[(u["dialogue_id"], u["pair_index"])]}
               for u in table["unlabelled"]]
    manifest = L.RECORD_DIR / f"{L.teacher_slug(model)}.sha256"
    return {
        "teacher": name, "model": model, "n_rows": N_ROWS,
        "row_id": "row index into data/features/dialogre_train_minilm-l6-v2.npz and "
                  "data/labeled/dialogre_train.json",
        "join": "(dialogue_id, pair_index) from the teacher's cache; cross-checked against "
                f"{out_file.as_posix()} by (dialogue_id, subject, object)",
        "abstention": "-1 = no label (failed dialogue or pair missing from the answer)",
        "cache_manifest": manifest.as_posix(),
        "cache_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "failed_dialogues": failed,
        "n_unlabelled_rows": int((vec < 0).sum()),
        "sha256_labels": _sha(vec),
        "labels": [int(v) for v in vec],
        "dialogue_id": [m["dialogue_id"] for m in meta],
        "pair_index": [int(m["pair_index"]) for m in meta],
        "flashlite_unlabelled_pairs": skipped,
    }


def write(name: str) -> Path:
    p = build(name)
    path = rows_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(p) + "\n", encoding="utf-8")
    _CACHE.pop(name, None)
    return path


def teacher_vector(name: str) -> np.ndarray:
    """37-way label index per feature row (-1 = no label), from the frozen file."""
    if name not in _CACHE:
        p = json.loads(rows_path(name).read_text(encoding="utf-8"))
        vec = np.array(p["labels"], dtype=np.int64)
        if len(vec) != N_ROWS or _sha(vec) != p["sha256_labels"]:
            raise RuntimeError(f"{rows_path(name)} is corrupt")
        _CACHE[name] = vec
    return _CACHE[name]


def main():
    ap = argparse.ArgumentParser(description="Freeze extra teachers' labels on the feature rows")
    ap.add_argument("--teachers", nargs="+", default=sorted(EXTRA_TEACHERS))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    for name in args.teachers:
        if args.check:
            saved = json.loads(rows_path(name).read_text(encoding="utf-8"))
            fresh = build(name)
            ok = saved["labels"] == fresh["labels"]
            print(f"{name}: {'matches' if ok else 'DIFFERS FROM'} the cache")
            if not ok:
                sys.exit(1)
        else:
            path = write(name)
            p = json.loads(path.read_text(encoding="utf-8"))
            print(f"{name}: {p['n_rows']} rows, {p['n_unlabelled_rows']} unlabelled, "
                  f"sha {p['sha256_labels']} -> {path}")


if __name__ == "__main__":
    main()
