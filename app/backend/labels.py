"""
Triple labelling (TRACK_A_UI_SPEC.md §2.6).

Sample first, then label. The 30-triple sample is a seeded draw stratified by
meeting in proportion to triple count (largest remainder), saved to
results/track_a/label_sample.json and committed BEFORE anyone labels.
add_label() refuses while the sample file is missing, untracked or modified
in git, so the order is enforced in code.

Labels are appended, never rewritten, to results/track_a/triple_labels.jsonl.
A label on a triple outside the sample is kept with in_sample = false and is
excluded from the metric.

What the number is: precision of the pipeline's triples on these 5 meetings,
so 1 - precision is the meeting-task noise rate (review Q1). It is not recall,
and these meetings are synthetic college staff meetings, not AMI.
"""
import json
import math
import random
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from typing import Callable, Dict, List, Optional

from . import config, meetings

SAMPLE_SIZE = 30
SAMPLE_SEED = 20261125
JUDGEMENTS = ["correct", "wrong", "unsure"]
# The Aug 31 audit's systematic error list.
ERROR_TYPES = {
    "direction_inverted": "Direction inverted (subject and object swapped)",
    "wrong_entity_type": "Wrong entity type",
    "number_as_entity": "Number or amount as an entity",
    "self_loop": "Self-loop",
    "overloaded_relation": "Overloaded relation (discussed / budget_for used loosely)",
    "placeholder_leakage": "Placeholder or ID leakage",
    "resolution_miss": "Entity resolution miss",
    "wrong_relation": "Wrong relation",
    # Added at Gate 2: the speaker-naming step swapped two speakers in
    # meeting_003 and two in meeting_005 (GATE2_REPORT.md, known limitation).
    "speaker_misattribution": "Speaker misattribution (the speaker-naming step put the wrong person's name on it)",
}


class LabelError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


# -------------------------------------------------------------------- sample

def allocate(counts: Dict[str, int], n: int) -> Dict[str, int]:
    """Largest-remainder allocation of n draws in proportion to counts.
    Ties on the remainder go to the earlier meeting id."""
    total = sum(counts.values())
    quotas = {m: n * c / total for m, c in counts.items()}
    alloc = {m: int(math.floor(q)) for m, q in quotas.items()}
    left = n - sum(alloc.values())
    for m in sorted(counts, key=lambda m: (-(quotas[m] - alloc[m]), m))[:left]:
        alloc[m] += 1
    return alloc


def draw_sample(seed: int = SAMPLE_SEED, n: int = SAMPLE_SIZE) -> Dict:
    by_meeting = {m: sorted(t.triple_id for t in meetings.frozen_triples(m)) for m in config.FROZEN_MEETINGS}
    alloc = allocate({m: len(v) for m, v in by_meeting.items()}, n)
    rng = random.Random(seed)
    picked = []
    for m in config.FROZEN_MEETINGS:                     # fixed order: reproducible from the seed
        picked.extend(sorted(rng.sample(by_meeting[m], alloc[m])))
    trip = {t.triple_id: t for m in config.FROZEN_MEETINGS for t in meetings.frozen_triples(m)}
    return {
        "seed": seed, "n": n,
        "method": ("random.Random(seed).sample per meeting, meetings in id order, "
                   "allocation by largest remainder in proportion to triple count"),
        "population": {m: len(v) for m, v in by_meeting.items()},
        "allocation": alloc,
        "triples": [{"triple_id": i, "meeting_id": trip[i].meeting_id,
                     "subject": trip[i].subject, "subject_type": trip[i].subject_type,
                     "relation": trip[i].relation, "object": trip[i].object,
                     "object_type": trip[i].object_type, "speaker": trip[i].speaker,
                     "timestamp": meetings.fmt_ts(trip[i].utterance_time),
                     "chunk_ids": trip[i].chunk_ids} for i in picked],
    }


def load_sample() -> Optional[Dict]:
    if not config.LABEL_SAMPLE.exists():
        return None
    return json.loads(config.LABEL_SAMPLE.read_text(encoding="utf-8"))


def create_sample(seed: int = SAMPLE_SEED) -> Dict:
    """Draw and save the sample, or return the saved one if it exists and
    reproduces from its own seed. A conflicting redraw is refused."""
    existing = load_sample()
    if existing is not None:
        redraw = draw_sample(existing["seed"], existing["n"])
        if [t["triple_id"] for t in redraw["triples"]] != [t["triple_id"] for t in existing["triples"]]:
            raise LabelError(409, "saved label_sample.json does not reproduce from its seed")
        if seed != existing["seed"]:
            raise LabelError(409, f"a sample with seed {existing['seed']} already exists; it is never redrawn")
        return {**existing, "created": False}
    s = draw_sample(seed)
    s["drawn_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    s["_note"] = ("Fixed 30-triple labelling sample (TRACK_A_UI_SPEC.md §2.6). Committed before any "
                  "labelling. Reproduce: app.backend.labels.draw_sample(seed).")
    config.LABEL_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    config.LABEL_SAMPLE.write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    return {**s, "created": True}


def sample_committed() -> bool:
    """True when label_sample.json is tracked in git and has no uncommitted changes."""
    rel = str(config.LABEL_SAMPLE.relative_to(config.REPO))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=config.REPO,
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=config.REPO,
                           capture_output=True).returncode == 0
    return tracked and clean


# -------------------------------------------------------------------- labels

def read_labels() -> List[Dict]:
    if not config.TRIPLE_LABELS.exists():
        return []
    return [json.loads(l) for l in config.TRIPLE_LABELS.read_text(encoding="utf-8").splitlines() if l.strip()]


def add_label(triple_id: str, judgement: str, annotator: str, error_type: Optional[str] = None,
              note: Optional[str] = None, committed_check: Callable[[], bool] = sample_committed) -> Dict:
    sample = load_sample()
    if sample is None or not committed_check():
        raise LabelError(409, "label_sample.json must be drawn and committed before any labelling")
    if meetings.frozen_triple_by_id(triple_id) is None:   # only the frozen meetings are labelled
        raise LabelError(404, f"unknown triple {triple_id}")
    if judgement not in JUDGEMENTS:
        raise LabelError(400, f"judgement must be one of {JUDGEMENTS}")
    if error_type is not None and error_type not in ERROR_TYPES:
        raise LabelError(400, f"error_type must be one of {list(ERROR_TYPES)}")
    if error_type is not None and judgement == "correct":
        raise LabelError(400, "a correct triple has no error type")
    annotator = (annotator or "").strip()
    if not annotator or len(annotator) > 60:
        raise LabelError(400, "annotator name is required (max 60 characters)")
    rec = {"triple_id": triple_id, "judgement": judgement, "error_type": error_type,
           "annotator": annotator, "note": (note or "").strip()[:500] or None,
           "in_sample": triple_id in {t["triple_id"] for t in sample["triples"]},
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with config.TRIPLE_LABELS.open("a", encoding="utf-8") as f:     # append-only
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ------------------------------------------------------------------- summary

def wilson(x: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    if n == 0:
        return None
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(centre - half, 4), round(centre + half, 4)]


def cohen_kappa(a: List[str], b: List[str]) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe >= 1 else round((po - pe) / (1 - pe), 4)


def _precision(js: List[str]) -> Dict:
    c, w, u = js.count("correct"), js.count("wrong"), js.count("unsure")
    n = c + w
    return {"labelled": len(js), "correct": c, "wrong": w, "unsure": u,
            "precision": round(c / n, 4) if n else None, "wilson_95": wilson(c, n),
            "note": "precision = correct / (correct + wrong); unsure excluded"}


def summary() -> Dict:
    sample = load_sample()
    sample_ids = [t["triple_id"] for t in sample["triples"]] if sample else []
    latest: Dict = {}
    out_of_sample = 0
    for rec in read_labels():                       # last label per (annotator, triple) wins
        if rec.get("in_sample"):
            latest[(rec["annotator"], rec["triple_id"])] = rec
        else:
            out_of_sample += 1
    by_annot = defaultdict(dict)
    for (a, t), rec in latest.items():
        by_annot[a][t] = rec
    errors = Counter(rec["error_type"] for rec in latest.values()
                     if rec["judgement"] == "wrong" and rec.get("error_type"))
    agreement = []
    for a, b in combinations(sorted(by_annot), 2):
        both = sorted(set(by_annot[a]) & set(by_annot[b]))
        ja = [by_annot[a][t]["judgement"] for t in both]
        jb = [by_annot[b][t]["judgement"] for t in both]
        agreement.append({"annotators": [a, b], "shared_triples": len(both),
                          "raw_agreement": round(sum(x == y for x, y in zip(ja, jb)) / len(both), 4) if both else None,
                          "cohen_kappa": cohen_kappa(ja, jb)})
    covered = {t for (_, t) in latest}
    return {
        "sample_size": len(sample_ids), "sample_seed": sample["seed"] if sample else None,
        "sample_triples_labelled": len(covered),
        "per_annotator": {a: _precision([r["judgement"] for r in d.values()]) for a, d in sorted(by_annot.items())},
        "pooled": _precision([r["judgement"] for r in latest.values()]),
        "error_types": {k: errors.get(k, 0) for k in ERROR_TYPES},
        "agreement": agreement,
        "labels_outside_sample": out_of_sample,
        "what_this_measures": ("Precision of the pipeline's triples on the 5 frozen meetings (1 - precision "
                               "is the meeting-task noise rate). Not recall. Not an AMI number: these are "
                               "synthetic college staff meetings."),
    }


def labelled_sample_ids() -> set:
    return {r["triple_id"] for r in read_labels() if r.get("in_sample")}


def latest_by_triple() -> Dict[str, List[Dict]]:
    """triple id -> the latest label from each annotator (for the meeting view)."""
    latest: Dict = {}
    for rec in read_labels():
        latest[(rec["annotator"], rec["triple_id"])] = rec
    out: Dict[str, List[Dict]] = defaultdict(list)
    for (a, t), rec in sorted(latest.items()):
        out[t].append({"annotator": a, "judgement": rec["judgement"], "error_type": rec.get("error_type"),
                       "timestamp": rec["timestamp"]})
    return dict(out)
