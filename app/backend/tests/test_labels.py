"""
Labelling (spec §2.6, §2.7): the sample is reproducible from its seed, the
labels file is append-only, labelling waits for the committed sample.
Never touches the real triple_labels.jsonl.

    app/backend/venv/bin/python -m app.backend.tests.test_labels
"""
import json
import os
import tempfile
from pathlib import Path

from .. import config, labels
from ._harness import check, raises, run

REAL_LABELS = config.TRIPLE_LABELS


def test_sample_reproducible():
    saved = labels.load_sample()
    check("committed sample exists", saved is not None)
    a, b = labels.draw_sample(saved["seed"]), labels.draw_sample(saved["seed"])
    ids = lambda s: [t["triple_id"] for t in s["triples"]]
    check("same seed -> same 30 triples, twice", ids(a) == ids(b) and len(ids(a)) == 30)
    check("redraw equals the committed file", ids(a) == ids(saved))
    check("a different seed gives a different sample", ids(labels.draw_sample(saved["seed"] + 1)) != ids(a))
    check("allocation 3/6/8/7/6 by largest remainder",
          saved["allocation"] == {"meeting_001": 3, "meeting_002": 6, "meeting_003": 8, "meeting_004": 7, "meeting_005": 6},
          str(saved["allocation"]))
    check("allocate() sums to n", sum(labels.allocate({"a": 47, "b": 96, "c": 132}, 30).values()) == 30)
    check("no duplicate triples", len(set(ids(saved))) == 30)
    e = raises("a redraw with another seed is refused", lambda: labels.create_sample(saved["seed"] + 1), labels.LabelError)
    check("refusal is 409", e is not None and e.status == 409)
    check("sample committed in git", labels.sample_committed())


def _with_temp_labels(fn):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    os.unlink(path)
    config.TRIPLE_LABELS = Path(path)
    try:
        fn(Path(path))
    finally:
        config.TRIPLE_LABELS = REAL_LABELS
        if os.path.exists(path):
            os.unlink(path)


def test_labels_append_only():
    real_before = REAL_LABELS.exists()

    def body(p):
        ok = lambda: True
        sample_ids = [t["triple_id"] for t in labels.load_sample()["triples"]]
        labels.add_label(sample_ids[0], "correct", "Ann", committed_check=ok)
        first = p.read_bytes()
        labels.add_label(sample_ids[1], "wrong", "Ann", error_type="wrong_relation", committed_check=ok)
        second = p.read_bytes()
        check("second label appended: file grows and keeps its first line byte for byte",
              second.startswith(first) and len(second) > len(first))
        labels.add_label(sample_ids[0], "wrong", "Ann", error_type="direction_inverted", committed_check=ok)
        third = p.read_bytes()
        check("relabelling appends instead of rewriting", third.startswith(second) and third.count(b"\n") == 3)
        out_id = next(t.triple_id for t in __import__("app.backend.meetings", fromlist=["x"]).all_triples()
                      if t.triple_id not in sample_ids)
        rec = labels.add_label(out_id, "correct", "Ann", committed_check=ok)
        check("label outside the sample stored with in_sample = false", rec["in_sample"] is False)
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
        check("each record has triple, judgement, annotator, timestamp",
              all(k in rows[0] for k in ("triple_id", "judgement", "annotator", "timestamp", "in_sample")))

        s = labels.summary()
        check("summary uses the latest label per annotator and triple (0 correct, 2 wrong)",
              (s["per_annotator"]["Ann"]["correct"], s["per_annotator"]["Ann"]["wrong"]) == (0, 2),
              str(s["per_annotator"]))
        check("out-of-sample label excluded from the metric", s["labels_outside_sample"] == 1)
        check("error types counted", s["error_types"]["direction_inverted"] == 1 and s["error_types"]["wrong_relation"] == 1)

        labels.add_label(sample_ids[0], "wrong", "Ben", committed_check=ok)
        labels.add_label(sample_ids[1], "correct", "Ben", committed_check=ok)
        ag = labels.summary()["agreement"]
        check("two annotators: raw agreement and kappa reported",
              len(ag) == 1 and ag[0]["shared_triples"] == 2 and ag[0]["raw_agreement"] == 0.5, str(ag))

        raises("unknown triple refused", lambda: labels.add_label("meeting_001:t999", "correct", "Ann", committed_check=ok),
               labels.LabelError)
        raises("bad judgement refused", lambda: labels.add_label(sample_ids[2], "maybe", "Ann", committed_check=ok),
               labels.LabelError)
        raises("error type on a correct triple refused",
               lambda: labels.add_label(sample_ids[2], "correct", "Ann", error_type="self_loop", committed_check=ok),
               labels.LabelError)
        raises("missing annotator refused", lambda: labels.add_label(sample_ids[2], "correct", "  ", committed_check=ok),
               labels.LabelError)
        before = p.read_bytes()
        e = raises("labelling refused while the sample is not committed",
                   lambda: labels.add_label(sample_ids[2], "correct", "Ann", committed_check=lambda: False),
                   labels.LabelError)
        check("refusal is 409 and writes nothing", e is not None and e.status == 409 and p.read_bytes() == before)

    _with_temp_labels(body)
    check("real triple_labels.jsonl untouched", REAL_LABELS.exists() == real_before)


def test_statistics():
    lo, hi = labels.wilson(8, 10)
    check("Wilson 8/10 = [0.4902, 0.9433]", (lo, hi) == (0.4902, 0.9433), f"{lo}, {hi}")
    check("Wilson n=0 is None", labels.wilson(0, 0) is None)
    check("kappa: perfect agreement = 1", labels.cohen_kappa(["correct", "wrong"], ["correct", "wrong"]) == 1.0)
    k = labels.cohen_kappa(["correct", "correct", "wrong", "wrong"], ["correct", "wrong", "wrong", "wrong"])
    check("kappa example = 0.5", k == 0.5, str(k))


if __name__ == "__main__":
    run([test_sample_reproducible, test_labels_append_only, test_statistics])
