"""
§2.1 parser checks (TRACK_A_UI_SPEC.md). Run from capstone_pipeline:

    app/backend/venv/bin/python -m app.backend.tests.test_parser_checks

One test per silent failure found at Gate 1, plus the Aug 30 input. Each of
the five used to come back as a "successful" parse of the wrong thing. Now
each either parses correctly (where the format can be read unambiguously) or
raises ParseError with the numbers.
"""
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from preprocessing.transcript_parser import (
    ParseError, parse_transcript, normalise_speaker_id, MAX_UTTERANCE_CHARS,
)
from preprocessing.chunking import chunk_transcript

from .. import config
from ._harness import check, raises, run


def tmp(content: str, suffix: str) -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    Path(path).write_text(content, encoding="utf-8")
    return path


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


# --------------------------------------------------------------- Aug 30 input

def test_aug30_input_parses():
    """Before 4ba3657 this returned 0 utterances with no error, and the
    pipeline exited 0 with 'No triples found'."""
    p = tmp("Speaker 0: Good morning.\nSpeaker 1: Morning, ma'am.\n", ".txt")
    t = quiet(parse_transcript, p)
    check("Aug 30: 2 utterances", len(t.utterances) == 2, str(len(t.utterances)))
    check("Aug 30: speakers SPEAKER_0, SPEAKER_1",
          [u.speaker_id for u in t.utterances] == ["SPEAKER_0", "SPEAKER_1"],
          str([u.speaker_id for u in t.utterances]))
    check("Aug 30: text kept", t.utterances[1].text == "Morning, ma'am.")


# ------------------------------------------------------ five silent failures

def test_B_srt_without_speaker_labels_raises():
    """Was: 2 utterances, all speaker UNKNOWN, no error."""
    p = tmp("1\n00:00:00,300 --> 00:00:01,500\nGood morning, everyone.\n\n"
            "2\n00:00:02,580 --> 00:00:04,740\nThanks for coming.\n", ".srt")
    e = raises("B: unlabelled .srt raises ParseError", lambda: parse_transcript(p), ParseError)
    if e:
        checks = {f["check"] for f in e.failures}
        check("B: flags too_few_speakers", "too_few_speakers" in checks, str(checks))
        check("B: flags low_parse_fraction", "low_parse_fraction" in checks, str(checks))
        check("B: numbers say 0 of 2 cues labelled",
              e.numbers["subtitle_cues_parsed"] == 0 and e.numbers["subtitle_cues_total"] == 2,
              str(e.numbers))
        check("B: UNKNOWN turns counted", e.numbers["unknown_speaker_utterances"] == 2)


def test_C_srt_double_space_label_parses():
    """Was: all UNKNOWN, with 'Speaker  0:' left in the text. Unambiguous, so
    the fix is to read it, not to reject it."""
    p = tmp("1\n00:00:00,300 --> 00:00:01,500\nSpeaker  0: Good morning.\n\n"
            "2\n00:00:02,580 --> 00:00:04,740\nSpeaker  1 : Thanks.\n", ".srt")
    t = parse_transcript(p)
    check("C: speakers read", [u.speaker_id for u in t.utterances] == ["SPEAKER_0", "SPEAKER_1"],
          str([u.speaker_id for u in t.utterances]))
    check("C: label stripped from text",
          [u.text for u in t.utterances] == ["Good morning.", "Thanks."],
          str([u.text for u in t.utterances]))


def test_D_txt_with_name_labels_raises():
    """Was: ONE utterance holding all three lines (the name-labelled lines were
    treated as continuations of SPEAKER_00's turn)."""
    p = tmp("Speaker 0: Good morning.\nJayashree: Ramesh, start with the syllabus.\n"
            "Ramesh: Sure, ma'am.\n", ".txt")
    e = raises("D: name-labelled .txt raises ParseError", lambda: quiet(parse_transcript, p), ParseError)
    if e:
        checks = {f["check"] for f in e.failures}
        check("D: flags low_parse_fraction", "low_parse_fraction" in checks, str(checks))
        check("D: numbers say 1 of 3 lines parsed",
              e.numbers["lines_parsed"] == 1 and e.numbers["lines_total"] == 3, str(e.numbers))
        check("D: unparsed lines shown", "Jayashree: Ramesh, start with the syllabus." in e.numbers["unparsed_examples"])


def test_E_srt_without_blank_lines_parses():
    """Was: ONE utterance with the next cues' indexes and timestamps glued into
    its text. Cues are now found by their timestamp lines."""
    p = tmp("1\n00:00:00,300 --> 00:00:01,500\nSpeaker 0: Good morning.\n"
            "2\n00:00:02,580 --> 00:00:04,740\nSpeaker 1: Thanks.\n"
            "3\n00:00:05,000 --> 00:00:06,000\nSpeaker 2: Hi.\n", ".srt")
    t = parse_transcript(p)
    check("E: 3 utterances", len(t.utterances) == 3, str([(u.speaker_id, u.text) for u in t.utterances]))
    check("E: speakers", [u.speaker_id for u in t.utterances] == ["SPEAKER_0", "SPEAKER_1", "SPEAKER_2"])
    check("E: no index or timestamp in text", [u.text for u in t.utterances] == ["Good morning.", "Thanks.", "Hi."],
          str([u.text for u in t.utterances]))
    check("E: real timings", [u.start_time for u in t.utterances] == [0.3, 2.58, 5.0])


def test_F_mixed_layouts_raises():
    """Was: only the one legacy line survived; both Speaker N: lines were
    dropped because 'any legacy match' switched the whole file to legacy."""
    p = tmp("SPEAKER 00 (0:00:01 - 0:00:05): Hello.\nSpeaker 1: Hi there.\nSpeaker 2: Hey.\n", ".txt")
    e = raises("F: mixed layouts raise ParseError", lambda: quiet(parse_transcript, p), ParseError)
    if e:
        check("F: reason low_parse_fraction", e.reason == "low_parse_fraction", e.reason)
        check("F: 2 of 3 lines parsed (majority layout), not 1",
              e.numbers["lines_parsed"] == 2, str(e.numbers))


# -------------------------------------------------------------- other checks

def test_giant_utterance_raises():
    long_text = "word " * (MAX_UTTERANCE_CHARS // 5 + 50)
    p = tmp(f"Speaker 0: Hello.\nSpeaker 1: {long_text}\nSpeaker 0: Bye.\n", ".txt")
    e = raises("giant utterance raises ParseError", lambda: quiet(parse_transcript, p), ParseError)
    if e:
        check("giant: reason utterance_too_long", e.reason == "utterance_too_long", e.reason)


def test_single_speaker():
    p = tmp("Speaker 0: Just me.\nSpeaker 0: Still me.\n", ".txt")
    raises("single speaker raises by default", lambda: quiet(parse_transcript, p), ParseError)
    t = quiet(parse_transcript, p, min_speakers=1)
    check("single speaker allowed with min_speakers=1", len(t.utterances) == 2)


def test_no_utterances_is_still_a_valueerror():
    p = tmp("this file has no speaker lines whatsoever\n", ".txt")
    e = raises("empty raises ParseError", lambda: parse_transcript(p), ParseError)
    check("ParseError is a ValueError (old callers still catch it)", isinstance(e, ValueError))
    if e:
        check("empty: reason no_utterances", e.reason == "no_utterances", e.reason)


def test_parse_error_to_dict():
    p = tmp("1\n00:00:00,300 --> 00:00:01,500\nGood morning.\n\n2\n00:00:02,000 --> 00:00:03,000\nHi.\n", ".srt")
    try:
        parse_transcript(p)
        check("to_dict: raised", False)
    except ParseError as e:
        d = e.to_dict()
        check("to_dict: has message, reason, failures, numbers",
              all(k in d for k in ("message", "reason", "failures", "numbers")), str(d.keys()))
        check("to_dict: JSON-serialisable", bool(json.dumps(d)))


def test_speaker_id_normalisation():
    forms = ["Speaker 0", "SPEAKER 00", "speaker_00", "[SPEAKER_00]", "SPEAKER_0"]
    check("all forms -> SPEAKER_0", {normalise_speaker_id(f) for f in forms} == {"SPEAKER_0"},
          str({f: normalise_speaker_id(f) for f in forms}))
    check("SPEAKER_12 kept", normalise_speaker_id("Speaker 12") == "SPEAKER_12")
    leg = tmp("SPEAKER_00 (0:00:01 - 0:00:05): Hi.\nSPEAKER_01 (0:00:06 - 0:00:09): Hello.\n", ".txt")
    srt = tmp("1\n00:00:01,000 --> 00:00:05,000\n[SPEAKER_00]: Hi.\n\n2\n00:00:06,000 --> 00:00:09,000\nSpeaker 1: Hello.\n", ".srt")
    a = [u.speaker_id for u in parse_transcript(leg).utterances]
    b = [u.speaker_id for u in parse_transcript(srt).utterances]
    check("legacy .txt and .srt give the same ids", a == b == ["SPEAKER_0", "SPEAKER_1"], f"{a} vs {b}")


# ------------------------------------------------------ the five real meetings

def test_frozen_meetings_unchanged():
    """The fix must not change how the frozen meetings parse or window."""
    expected = {"meeting_001": (89, 9), "meeting_002": (110, 11), "meeting_003": (143, 14),
                "meeting_004": (123, 12), "meeting_005": (134, 13)}
    for m, (n_utt, n_win) in expected.items():
        t = parse_transcript(str(config.TRANSCRIPTS_DIR / f"{m}.srt"))
        w = chunk_transcript(t, config.WINDOW_SIZE, config.WINDOW_OVERLAP)
        ids = sorted({u.speaker_id for u in t.utterances})
        check(f"{m}: {n_utt} utterances, {n_win} windows, SPEAKER_0..3",
              (len(t.utterances), len(w), ids) == (n_utt, n_win, ["SPEAKER_0", "SPEAKER_1", "SPEAKER_2", "SPEAKER_3"]),
              f"{len(t.utterances)}, {len(w)}, {ids}")
    real_txt = config.AUDIO_DIR / "meeting_001.txt"
    if real_txt.exists():
        t = quiet(parse_transcript, str(real_txt), prefer_srt=False)
        check("real diarizer .txt passes the checks", len(t.utterances) == 27, str(len(t.utterances)))


if __name__ == "__main__":
    run([test_aug30_input_parses,
         test_B_srt_without_speaker_labels_raises, test_C_srt_double_space_label_parses,
         test_D_txt_with_name_labels_raises, test_E_srt_without_blank_lines_parses,
         test_F_mixed_layouts_raises,
         test_giant_utterance_raises, test_single_speaker, test_no_utterances_is_still_a_valueerror,
         test_parse_error_to_dict, test_speaker_id_normalisation, test_frozen_meetings_unchanged])
