"""Before / after comparison of the panel bank runs (run 3, step 5).

    app/backend/venv/bin/python -m app.backend.scripts.compare_panel_bank

Reads results/track_a/panel_bank/baseline.json and after.json; writes
compare.json and prints: per category before and after, the share of answers
each mode produced, p50 / p95 latency, and the 10 answers this script is least
sure of, with question, answer lines and citations, for a person to read.

"Least sure" is ranked by stated signals only, never by judging correctness:
lines kept for a question whose category expects none (uncovered, off topic,
write/break); the gate overruling the model (gate_unverified); lines dropped
as off subject while others were kept; evidence that only quotes a figure;
answers in the reprocessed meetings' speaker questions; vague questions with
many lines; and a large change in which meetings answered from before to after.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DIR = REPO / "results" / "track_a" / "panel_bank"
EXPECT_NONE = {"uncovered", "off_topic", "write_break"}


def load(name):
    return json.loads((DIR / name).read_text())


def shares(rows):
    c = Counter(str(r.get("mode")) for r in rows)
    return {k: f"{v} ({100 * v / len(rows):.0f}%)" for k, v in c.most_common()}


def unsure_score(b, a):
    """(score, reasons) for one question's after row."""
    s, why = 0.0, []
    resp = a.get("response") or {}
    ans = resp.get("answer") or {}
    lines = a.get("lines_returned") or 0
    if a["category"] in EXPECT_NONE and lines:
        s += 5; why.append(f"{lines} line(s) kept for a '{a['category']}' question")
    if ans.get("gate_unverified"):
        s += 2; why.append(f"gate overruled the model for {', '.join(ans['gate_unverified'])}")
    if (ans.get("lines_dropped_irrelevant") or 0) and lines:
        s += 1.5; why.append(f"{ans['lines_dropped_irrelevant']} line(s) dropped as off subject, {lines} kept")
    fig_only = [m["meeting_id"] for m in ans.get("meetings", []) if m.get("status") == "answered"
                and m.get("gate_notes") and not re.search(r"[A-Za-z]{4,}", re.sub(r"lakhs?|locks?|rupees?|per", "",
                                                                                     m["gate_notes"], flags=re.I))]
    if fig_only:
        s += 1.5; why.append(f"evidence only quotes a figure in {', '.join(fig_only)}")
    if a["category"] == "speaker_fix" and lines:
        s += 1.5; why.append("speaker question in a reprocessed meeting")
    if a["category"] == "vague" and lines >= 8:
        s += 1; why.append(f"vague question, {lines} lines")
    before = set(b.get("answered_meetings") or [])
    after = set(a.get("answered_meetings") or [])
    if before ^ after and (before or after):
        s += 0.5 * len(before ^ after); why.append(f"answered meetings changed {sorted(before)} -> {sorted(after)}")
    if a.get("mode") == "none" and a["category"] not in EXPECT_NONE:
        s += 2; why.append("no answer to a question about the meetings")
    return s, why


def main():
    base, after = load("baseline.json"), load("after.json")
    b_rows = {r["id"]: r for r in base["rows"]}
    a_rows = {r["id"]: r for r in after["rows"]}
    cats = list(dict.fromkeys(r["category"] for r in after["rows"]))
    table = []
    print(f"{'category':<12} | {'empty b/a':>9} | {'lines b/a':>9} | {'drop-unc b/a':>12} | {'drop-irr a':>10} | "
          f"{'cyErr b/a':>9} | {'p50 b/a':>11} | {'p95 b/a':>11} | modes after")
    for cat in cats + ["ALL"]:
        sb, sa = base["summary"][cat], after["summary"][cat]
        row = {"category": cat, "before": sb, "after": sa}
        table.append(row)
        print(f"{cat:<12} | {sb['empty_answer']:>4}/{sa['empty_answer']:<4} | {sb['lines_returned']:>4}/{sa['lines_returned']:<4} | "
              f"{sb['lines_dropped_uncited']:>6}/{sa['lines_dropped_uncited']:<5} | {sa['lines_dropped_irrelevant']:>10} | "
              f"{sb['cypher_error']:>4}/{sa['cypher_error']:<4} | {sb['latency_p50_s']:>5}/{sa['latency_p50_s']:<5} | "
              f"{sb['latency_p95_s']:>5}/{sa['latency_p95_s']:<5} | {sa['modes']}")
    mode_share = {"before": shares(base["rows"]), "after": shares(after["rows"])}
    print("\nmode share before:", mode_share["before"])
    print("mode share after: ", mode_share["after"])
    ranked = []
    for qid, a in a_rows.items():
        if a.get("route") in ("refused", "meta", "off_topic"):
            continue                       # no answer lines to read: the router answered or refused
        sc, why = unsure_score(b_rows.get(qid, {}), a)
        if sc > 0:
            ranked.append((sc, qid, why))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    least_sure = []
    for sc, qid, why in ranked[:10]:
        a = a_rows[qid]
        resp = a.get("response") or {}
        ans = resp.get("answer") or {}
        item = {"id": qid, "category": a["category"], "question": a["question"], "mode": a.get("mode"),
                "route": a.get("route"), "message": a.get("message"), "why_listed": why, "score": sc,
                "asked_subject": ans.get("asked_subject"),
                "lines": [{"meeting": m["meeting_id"], "text": l["text"], "speaker": l["citation"]["speaker"],
                           "time": l["citation"]["timestamp"], "utterance": l["citation"]["utterance"],
                           "quote": l["citation"]["quote"]}
                          for m in ans.get("meetings", []) for l in m.get("lines", [])],
                "meta_lines": ans.get("meta_lines") or [],
                "gate_notes": {m["meeting_id"]: m.get("gate_notes") for m in ans.get("meetings", [])}}
        least_sure.append(item)
    out = {"_note": __doc__.split("\n\n")[0], "baseline_code": base["code"], "after_code": after["code"],
           "table": table, "mode_share": mode_share, "least_sure": least_sure}
    (DIR / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nleast sure:", [(x["id"], x["category"], x["score"]) for x in least_sure])
    print(f"wrote {(DIR / 'compare.json').relative_to(REPO)}")


if __name__ == "__main__":
    main()
