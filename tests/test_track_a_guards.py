"""
Guards added in TRACK_A_UI_FINAL.md run 1, Phase 2 (pipeline side). Run from
capstone_pipeline:

    venv/bin/python tests/test_track_a_guards.py

No network, no LLM call, no write to any graph. The only Neo4j connection is
to an unused port (bolt://127.0.0.1:1), to prove the pipeline fails loudly.

  - pipeline.py exits non-zero with a clear error when Neo4j is unreachable,
    instead of silently writing a flat-file graph (item 3)
  - a CLI run never writes to output/ (item 2); against the measured graph it
    refuses --clear-graph and the 5 frozen meeting ids
  - a script character with no voice is an error, not Priya's voice (item 4)
  - speaker-naming warnings: named by elimination, named after someone the
    speaker addresses; the mapping itself is unchanged (item 5)
"""
import asyncio
import hashlib
import json
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "test_scripts"))

from utils.models import Utterance, MeetingTranscript
from preprocessing import speaker_naming
from preprocessing.speaker_naming import (
    infer_speaker_names, resolve_speakers, speaker_warnings, addressed_names,
)
from preprocessing.transcript_parser import parse_transcript
import pipeline
import generate_audio

_passed, _failed = 0, 0
FROZEN_FILES = ["output/coverage.json", "output/adherence_constrained.json"] + \
               [f"output/triples_meeting_00{i}.json" for i in range(1, 6)]


def check(name, cond, extra=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"PASS  {name}" + (f"  ({extra})" if extra else ""))
    else:
        _failed += 1
        print(f"FAIL  {name}" + (f"  ({extra})" if extra else ""))


def _hashes():
    return {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in FROZEN_FILES}


def _args(**kw):
    base = dict(output_dir=tempfile.mkdtemp(), no_neo4j=False, neo4j_uri="bolt://localhost:7687",
                neo4j_user="neo4j", neo4j_password="x", clear_graph=False)
    base.update(kw)
    return Namespace(**base)


def _raises(fn):
    try:
        fn()
    except BaseException as e:      # SystemExit is not an Exception
        return e
    return None


# ------------------------------------------------------------- item 3: Neo4j

def test_unreachable_neo4j_fails_loudly():
    out = Path(tempfile.mkdtemp())
    e = _raises(lambda: pipeline.build_graph(_args(output_dir=str(out), neo4j_uri="bolt://127.0.0.1:1")))
    check("build_graph: unreachable Neo4j raises", isinstance(e, pipeline.Neo4jUnavailable), repr(e)[:120])
    check("build_graph: the error is a SystemExit (non-zero exit)", isinstance(e, SystemExit) and e.code)
    check("build_graph: message names the URI and the fix",
          e is not None and "127.0.0.1:1" in str(e.code) and "--no-neo4j" in str(e.code))
    check("build_graph: no flat-file graph written", not any(out.iterdir()), str(list(out.iterdir())))


def test_cli_exits_nonzero_without_neo4j():
    before = _hashes()
    out = tempfile.mkdtemp()
    r = subprocess.run(
        [sys.executable, "pipeline.py", "--input", "test_data/processed/meeting_001.srt",
         "--meeting-id", "guard_test", "--extractor", "mock", "--no-resolve-speakers",
         "--neo4j-uri", "bolt://127.0.0.1:1", "--output-dir", out],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    check("CLI: exit code is non-zero", r.returncode != 0, f"exit {r.returncode}")
    check("CLI: clear error on stderr", "Could not connect to Neo4j" in r.stderr, r.stderr[-200:])
    check("CLI: no fallback message, no 'PIPELINE COMPLETE'",
          "Falling back" not in r.stdout and "PIPELINE COMPLETE" not in r.stdout)
    check("CLI: nothing written to its output dir", not any(Path(out).iterdir()))
    check("CLI: frozen output/ files unchanged", _hashes() == before)


def test_no_neo4j_is_explicit_flat_file():
    out = Path(tempfile.mkdtemp())
    g = pipeline.build_graph(_args(output_dir=str(out), no_neo4j=True))
    check("--no-neo4j still gives a flat-file graph", type(g).__name__ == "FlatFileGraph")


# ------------------------------------------------------- item 2: output paths

def test_output_dir_never_frozen():
    for bad in ["output", "./output", str(REPO / "output"), "output/sub"]:
        e = _raises(lambda: pipeline.check_run_allowed(_args(output_dir=bad, no_neo4j=True), []))
        check(f"output dir {bad!r} refused", e is not None and "frozen" in str(e), repr(e)[:100])
    e = _raises(lambda: pipeline.check_run_allowed(_args(no_neo4j=True), []))
    check("a temp output dir is allowed", e is None, repr(e))


def test_cli_default_output_dir_is_not_output():
    before = _hashes()
    r = subprocess.run([sys.executable, "pipeline.py", "--help"], cwd=REPO, capture_output=True, text=True)
    check("--help documents the new default", "cli_runs" in r.stdout and "never output/" in r.stdout)
    check("--help hides the password option", "--neo4j-password" not in r.stdout)
    check("frozen output/ files unchanged", _hashes() == before)


def test_measured_graph_guards():
    e = _raises(lambda: pipeline.check_run_allowed(_args(clear_graph=True), []))
    check("--clear-graph refused on the measured URI", e is not None and "clear-graph" in str(e))
    e = _raises(lambda: pipeline.check_run_allowed(_args(), ["meeting_003"]))
    check("frozen id refused on the measured URI", e is not None and "meeting_003" in str(e))
    e = _raises(lambda: pipeline.check_run_allowed(_args(neo4j_uri="bolt://localhost:7688"), ["meeting_003"]))
    check("frozen id allowed on the demo URI (7688)", e is None, repr(e))
    e = _raises(lambda: pipeline.check_run_allowed(_args(), ["meeting_006"]))
    check("a new id is allowed on the measured URI", e is None, repr(e))


# ------------------------------------------------------------ item 4: voices

def test_unknown_character_is_an_error():
    e = _raises(lambda: generate_audio.voice_for("BOB"))
    check("voice_for: unknown character raises", isinstance(e, generate_audio.UnknownCharacterError), repr(e))
    check("voice_for: no Priya fallback left", not hasattr(generate_audio, "DEFAULT_VOICE"))
    check("voice_for: known character", generate_audio.voice_for("PAVAN") == "en-US-GuyNeural")
    e = _raises(lambda: generate_audio.check_voices([("PAVAN", "a"), ("BOB", "b"), ("ALICE", "c")]))
    check("check_voices: names every unknown character at once",
          e is not None and "ALICE" in str(e) and "BOB" in str(e), str(e))
    e = _raises(lambda: generate_audio.check_voices([("JAYASHREE", "a"), ("SPEAKER_01", "b")]))
    check("check_voices: two characters sharing a voice refused", e is not None and "share" in str(e), str(e))
    e = _raises(lambda: asyncio.run(generate_audio.generate_line("BOB", "hello", 0, tempfile.mkdtemp())))
    check("generate_line: fails on the voice before any TTS call",
          isinstance(e, generate_audio.UnknownCharacterError), repr(e)[:100])
    for p in sorted((REPO / "test_scripts").glob("script_0*.txt")):
        e = _raises(lambda: generate_audio.check_voices(generate_audio.parse_script(str(p))))
        check(f"check_voices: {p.name} passes", e is None, repr(e)[:100])


# ---------------------------------------------------- item 5: speaker warnings

def _transcript(lines, meeting_id="m_test"):
    utts = [Utterance(speaker_id=s, text=t, start_time=float(i), end_time=float(i) + 1)
            for i, (s, t) in enumerate(lines)]
    return MeetingTranscript(meeting_id=meeting_id, utterances=utts, duration=float(len(utts)))


ROSTER_B = ["Jayashree", "Keshavan", "Kumar", "Priya"]
LABELS = ["SPEAKER_0", "SPEAKER_1", "SPEAKER_2", "SPEAKER_3"]


def test_sources_do_not_change_mapping():
    """The 005-style response: Ramesh is off the roster, elimination fills it."""
    speaker_naming._call_api = lambda *a, **k: json.dumps(
        {"SPEAKER_0": "Priya", "SPEAKER_1": "Ramesh", "SPEAKER_2": "Jayashree", "SPEAKER_3": "Kumar"})
    t = _transcript([(l, f"line {i}") for i, l in enumerate(LABELS)])
    plain = infer_speaker_names(t, roster=ROSTER_B)
    src = {}
    tracked = infer_speaker_names(t, roster=ROSTER_B, sources=src)
    check("sources: mapping identical with and without bookkeeping", plain == tracked, f"{plain} vs {tracked}")
    check("sources: SPEAKER_1 marked elimination", src.get("SPEAKER_1") == "elimination", str(src))
    check("sources: the other three marked model",
          all(src.get(l) == "model" for l in ("SPEAKER_0", "SPEAKER_2", "SPEAKER_3")), str(src))


def test_resolve_info_and_apply_false():
    speaker_naming._call_api = lambda *a, **k: json.dumps(
        {"SPEAKER_0": "Jayashree", "SPEAKER_1": "null", "SPEAKER_2": "Priya", "SPEAKER_3": "Keshavan"})
    t = _transcript([("SPEAKER_0", "Morning."), ("SPEAKER_1", "Kumar, can you prepare a note?"),
                     ("SPEAKER_2", "Sure."), ("SPEAKER_3", "Jaishree, hold on.")])
    info = {}
    m = resolve_speakers(t, roster=ROSTER_B, info=info, apply=False)
    check("resolve(apply=False): transcript keeps its diarization labels",
          [u.speaker_id for u in t.utterances] == LABELS)
    check("resolve: 003-style result reproduced (Kumar by elimination)",
          m.get("SPEAKER_1") == "Kumar" and info["sources"].get("SPEAKER_1") == "elimination", f"{m} {info}")
    kinds = {(w["label"], w["kind"]) for w in info["warnings"]}
    check("resolve: SPEAKER_1 flagged as named by elimination", ("SPEAKER_1", "named_by_elimination") in kinds)
    check("resolve: SPEAKER_1 flagged for addressing Kumar", ("SPEAKER_1", "named_after_addressee") in kinds)
    resolve_speakers(t, roster=ROSTER_B)
    check("resolve(apply=True): still renames as before",
          [u.speaker_id for u in t.utterances] == ["Jayashree", "Kumar", "Priya", "Keshavan"])


def test_addressed_names():
    cases = {
        "Jai Sri, Status.": ["Jai Sri"],
        "Okay. Jaishree, present the signature at the April meeting.": ["Jaishree"],
        "Thank you, Pavan.": ["Pavan"],
        "First, the GPU purchase. Pavan?": ["Pavan"],
        "Ramesh has gone back to them.": [],
    }
    for text, want in cases.items():
        got = addressed_names(text)
        ok = set(want) <= set(got) if want else "Ramesh" not in got    # a mention is not an address
        check(f"addressed_names({text!r})", ok, str(got))


def test_warnings_on_the_real_meetings():
    """The frozen naming maps, with the Aug 30 log's elimination labels."""
    maps = json.loads((REPO / "results/track_a/speaker_maps.json").read_text(encoding="utf-8"))["maps"]
    elim = {"meeting_003": "SPEAKER_1", "meeting_005": "SPEAKER_1"}
    got = {}
    for m in sorted(maps):
        t = parse_transcript(str(REPO / f"test_data/processed/{m}.srt"), meeting_id=m)
        src = {l: ("elimination" if elim.get(m) == l else "model") for l in maps[m]}
        got[m] = {(w["label"], w["kind"]) for w in speaker_warnings(t, maps[m], src)}
    for m in ("meeting_001", "meeting_002", "meeting_004"):
        check(f"{m}: no warnings (its names are right)", not got[m], str(got[m]))
    check("meeting_003: the chair (named Kumar) flagged for addressing Kumar",
          ("SPEAKER_1", "named_after_addressee") in got["meeting_003"], str(got["meeting_003"]))
    check("meeting_005: the chair (named Jayashree) flagged for addressing Jaishree",
          ("SPEAKER_2", "named_after_addressee") in got["meeting_005"], str(got["meeting_005"]))
    check("meeting_005: SPEAKER_1 flagged as named by elimination",
          ("SPEAKER_1", "named_by_elimination") in got["meeting_005"])
    check("warnings never rename anything", maps["meeting_005"]["SPEAKER_2"] == "Jayashree")


if __name__ == "__main__":
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        print(f"\n--- {fn.__name__} ---")
        fn()
    print(f"\n{'='*50}\n{_passed} passed, {_failed} failed")
    sys.exit(1 if _failed else 0)
