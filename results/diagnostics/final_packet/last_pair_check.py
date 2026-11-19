"""
Does a teacher drop the last pair of a dialogue the way Flash-Lite did?

For each teacher's cached answers on the 400 train dialogues: which pair indices
have no label, whether each is the dialogue's last index, how many items the
answer had vs pairs asked, and the dialogue's pair count. Run from capstone_pipeline/.
"""
import json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import labeling.label_corpus as L
from preprocessing.dialogre_parser import load_dialogre

UNITS = load_dialogre("data/raw/dialogre/train.json", limit=400)
TEACHERS = {"gemini-2.5-flash-lite": L.CACHE_DIR,
            "gemini-3.8-flash": Path(L.TEACHERS["gemini-3.8-flash"]["cache_dir"])}


def answer_items(raw):
    try:
        return L._json_object(raw)["labels"]
    except Exception:
        try:
            return json.loads(raw)["labels"]
        except Exception:
            return None


out = {}
missing_by_teacher = {}
answered = {}
for model, cdir in TEACHERS.items():
    rec = Counter()
    missing = []          # (dialogue_id, index, n_pairs, n_items, is_last)
    size_of_dialogues_with_gap = Counter()
    for u in UNITS:
        e = L.read_cache(L.cache_key(u, model), cdir)
        if e is None:
            rec["no_cache_entry"] += 1
            continue
        if e.get("status", "ok") != "ok":
            rec["failed_dialogues"] += 1
            continue
        n = len(u.pairs)
        items = answer_items(e["raw"])
        labels = L.parse_labels(e["raw"], n)
        gaps = [i for i in range(n) if i not in labels]
        rec["dialogues_ok"] += 1
        answered.setdefault(model, set()).add(u.dialogue_id)
        rec["pairs_asked"] += n
        if items is None:
            rec["unparseable"] += 1
            continue
        rec["items_returned"] += len(items)
        if len(items) < n:
            rec["answers_short"] += 1
        if len(items) > n:
            rec["answers_long"] += 1
        if gaps:
            rec["dialogues_with_gap"] += 1
            size_of_dialogues_with_gap[n] += 1
        for i in gaps:
            missing.append({"dialogue_id": u.dialogue_id, "index": i, "n_pairs": n,
                            "n_items": len(items), "is_last": i == n - 1})
    rec["unlabelled_pairs"] = len(missing)
    rec["unlabelled_last_pair"] = sum(m["is_last"] for m in missing)
    rec["unlabelled_in_answer_one_short"] = sum(m["n_items"] == m["n_pairs"] - 1 for m in missing)
    rec["min_pairs_in_dialogue_with_gap"] = min(size_of_dialogues_with_gap) if missing else None
    out[model] = {"counts": dict(rec), "dialogue_sizes_with_gap": dict(sorted(size_of_dialogues_with_gap.items())),
                  "missing": missing}
    missing_by_teacher[model] = {(m["dialogue_id"], m["index"]) for m in missing}

# the Flash-Lite gaps: did 3.8 Flash label those pairs?
both = answered.get("gemini-2.5-flash-lite", set()) & answered.get("gemini-3.8-flash", set())
lite = {g for g in missing_by_teacher["gemini-2.5-flash-lite"] if g[0] in both}
flash = {g for g in missing_by_teacher["gemini-3.8-flash"] if g[0] in both}
out["overlap"] = {"dialogues_answered_by_both": len(both), "lite_gaps": len(lite), "flash_gaps": len(flash),
                  "lite_gaps_flash_labelled": len(lite - flash), "both_unlabelled": len(lite & flash)}
# dialogues with >= 7 pairs, for scale
big = [u for u in UNITS if len(u.pairs) >= 7]
out["dialogues_with_7plus_pairs"] = {"n": len(big), "pairs": sum(len(u.pairs) for u in big)}

for model in TEACHERS:
    print(model, json.dumps(out[model]["counts"]), "sizes:", out[model]["dialogue_sizes_with_gap"])
print("overlap", out["overlap"], "7+ pair dialogues", out["dialogues_with_7plus_pairs"])
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if dest:
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("->", dest)
