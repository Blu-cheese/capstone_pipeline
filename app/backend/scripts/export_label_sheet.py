"""
Export the 30 sample triples to a sheet people can label before the UI
exists (Gate 2 decision 6).

    python -m app.backend.scripts.export_label_sheet

Writes results/track_a/label_sheet.csv (UTF-8 with BOM, so Excel opens it
cleanly). Fill in judgement, error_type, annotator and note, then post the
filled rows with app/backend/scripts/post_labels.py.

The app shows the pipeline's speaker names everywhere (Gate 2 decision 1).
This sheet adds the TRUE speaker for meeting_003 and meeting_005, where the
speaker-naming step swapped two people, so labellers judge against who
really spoke. The true identities come from the dialogue itself and match
the source scripts (test_scripts/script_03, script_05: Keshavan chairs).
"""
import csv

from .. import config, labels, meetings

# Pipeline speaker label -> real person, for the two affected meetings only.
TRUE_SPEAKER = {
    "meeting_003": {"SPEAKER_0": "Jayashree", "SPEAKER_1": "Keshavan", "SPEAKER_2": "Priya", "SPEAKER_3": "Kumar"},
    "meeting_005": {"SPEAKER_0": "Priya", "SPEAKER_1": "Jayashree", "SPEAKER_2": "Keshavan", "SPEAKER_3": "Kumar"},
}
SWAP_NOTE = {
    "meeting_003": "Names in this meeting's transcript are swapped by the pipeline: 'Kumar' is really Keshavan "
                   "(the chair) and 'Keshavan' is really Kumar. Judge against who really spoke.",
    "meeting_005": "Names in this meeting's transcript are swapped by the pipeline: 'Jayashree' is really Keshavan "
                   "(the chair) and 'Keshavan' is really Jayashree. Judge against who really spoke.",
}
COLUMNS = ["triple_id", "meeting_id", "subject", "relation", "object", "subject_type", "object_type",
           "timestamp", "speaker_in_app", "true_speaker", "speaker_note", "source_utterance", "window_text",
           "judgement", "error_type", "annotator", "note"]
OUT = config.RESULTS / "label_sheet.csv"


def main():
    sample = labels.load_sample()
    rows = []
    for s in sample["triples"]:
        t = meetings.frozen_triple_by_id(s["triple_id"])
        u = meetings.utterances(t.meeting_id)[t.utterance_index]
        chunk = meetings.chunk_by_id(t.chunk_ids[0])
        true = TRUE_SPEAKER.get(t.meeting_id, {}).get(u.speaker_id, u.speaker)
        rows.append({
            "triple_id": t.triple_id, "meeting_id": t.meeting_id, "subject": t.subject,
            "relation": t.relation, "object": t.object, "subject_type": t.subject_type,
            "object_type": t.object_type, "timestamp": meetings.fmt_ts(t.utterance_time),
            "speaker_in_app": u.speaker, "true_speaker": true,
            "speaker_note": SWAP_NOTE.get(t.meeting_id, ""),
            "source_utterance": f"{meetings.fmt_ts(u.start)} {u.speaker}: {u.text}",
            "window_text": chunk.text,
            "judgement": "", "error_type": "", "annotator": "", "note": "",
        })
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    changed = sum(r["speaker_in_app"] != r["true_speaker"] for r in rows)
    print(f"wrote {OUT.relative_to(config.REPO)}: {len(rows)} triples, "
          f"{changed} where the source utterance's speaker name is swapped in the app")


if __name__ == "__main__":
    main()
