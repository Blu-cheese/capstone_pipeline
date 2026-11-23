"""
Parse whisper-diarization output into MeetingTranscript.

Two .txt layouts exist in the wild, because whisper-diarization changed its
output format:

  LEGACY (pre-Sortformer, and the hand-written files in test_data/):
      SPEAKER 00 (0:00:01 - 0:00:05): Hello everyone, let's begin.

  CURRENT (commit 8d87f2e, Feb 2026 Sortformer refactor):
      Speaker 0: Hello everyone, let's begin.

The current format carries NO timestamps, so synthetic sequential ones are
generated for it. Both layouts are handled. The layout is chosen by which
regex matches more lines, so one stray line can't switch it.

diarize.py writes BOTH a .txt and a .srt for every run, and only the .srt
retains real timings - so parse_transcript() prefers a sibling .srt when one
exists. Prefer feeding .srt explicitly where you can.

Note: diarize.py writes with encoding="utf-8-sig", so these files carry a BOM.
Reading them as plain utf-8 leaves \\ufeff glued to the first line and breaks
the match on utterance #1. All reads here use utf-8-sig.

Speaker ids are normalised to one form, SPEAKER_<n> with no zero padding
("Speaker 0", "SPEAKER 00", "[SPEAKER_00]" all become SPEAKER_0). That is the
form whisper-diarization's .srt has always produced, and the one the five
frozen meetings were built from.

LOUD FAILURE (TRACK_A_UI_SPEC.md §2.1). Every parse is checked before it is
returned, and a failed check raises ParseError carrying the numbers:
  - at least one utterance
  - at least MIN_SPEAKERS distinct speakers (UNKNOWN does not count)
  - at least MIN_PARSED_FRACTION of the non-empty lines (.txt) or subtitle
    cues (.srt) parsed into a labelled speaker turn
  - no utterance longer than MAX_UTTERANCE_CHARS
Each of these exists because a malformed file used to parse "successfully"
into something wrong: zero turns, every turn as UNKNOWN, or one giant turn.
Pass validate=False only to test parsing mechanics on tiny fixtures.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.models import Utterance, MeetingTranscript


# Synthetic turn length for the timestamp-less format. Only needs to be
# monotonic and plausible - nothing downstream depends on it matching audio,
# and real timings are available via .srt.
SECONDS_PER_UTTERANCE = 4.0

# Parse checks. Real data for scale: the five meetings' longest .srt cue is
# 136 chars, the longest .txt turn 313, the hand-written legacy files' 278.
MIN_SPEAKERS = 2
MIN_PARSED_FRACTION = 0.9
MAX_UTTERANCE_CHARS = 1000


class ParseError(ValueError):
    """
    A transcript parsed into something unusable. Subclasses ValueError, which
    is what the zero-utterance case always raised, so existing callers that
    catch ValueError still do.
    """

    def __init__(self, path: str, failures: List[Dict], numbers: Dict):
        self.path = str(path)
        self.failures = failures            # [{"check": ..., "message": ...}]
        self.numbers = numbers
        name = Path(self.path).name
        super().__init__(f"{name}: " + "; ".join(f["message"] for f in failures))

    @property
    def reason(self) -> str:
        return self.failures[0]["check"] if self.failures else ""

    def to_dict(self) -> Dict:
        return {"path": self.path, "reason": self.reason,
                "message": str(self), "failures": self.failures,
                "numbers": self.numbers}


def parse_timestamp(ts: str) -> float:
    """Convert HH:MM:SS or H:MM:SS or MM:SS to seconds."""
    parts = ts.strip().split(":")
    parts = [float(p) for p in parts]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    elif len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


_SPEAKER_NUM = re.compile(r"(\d+)\s*$")


def normalise_speaker_id(raw: str) -> str:
    """'Speaker 0', 'SPEAKER 00', 'speaker_00', '[SPEAKER_00]' -> 'SPEAKER_0'."""
    m = _SPEAKER_NUM.search(raw.strip().strip("[]"))
    if not m:
        return raw.strip().upper().replace(" ", "_")
    return f"SPEAKER_{int(m.group(1))}"


LEGACY_LINE = re.compile(
    r'(SPEAKER[\s_]*\d+)\s*'
    r'\(([^)]+?)\s*-\s*([^)]+?)\)\s*:\s*'
    r'(.+)',
    re.IGNORECASE
)

# Current format: "Speaker 0: text". The literal "Speaker" keyword is
# required - matching any token before a colon would turn ordinary prose
# ("Okay: so the thing is") into a phantom speaker turn.
PLAIN_LINE = re.compile(r'^speaker[\s_]*(\d+)\s*:\s*(.+)$', re.IGNORECASE)


def _parse_legacy_lines(lines: List[str]) -> Tuple[List[Utterance], List[int]]:
    """Parse the timestamped `SPEAKER XX (start - end): text` layout.
    Returns the utterances and the indexes of the lines that parsed."""
    utterances: List[Utterance] = []
    parsed: List[int] = []
    for i, line in enumerate(lines):
        match = LEGACY_LINE.match(line)
        if not match:
            continue
        content = match.group(4).strip()
        if not content:
            continue
        parsed.append(i)
        utterances.append(Utterance(
            speaker_id=normalise_speaker_id(match.group(1)),
            text=content,
            start_time=parse_timestamp(match.group(2)),
            end_time=parse_timestamp(match.group(3)),
        ))
    return utterances, parsed


def _parse_plain_lines(
    lines: List[str],
    seconds_per_utterance: float = SECONDS_PER_UTTERANCE,
) -> Tuple[List[Utterance], List[int]]:
    """
    Parse the timestamp-less `Speaker N: text` layout, synthesizing a
    monotonic clock. Lines that don't start a new turn are appended to the
    previous one rather than dropped - and are NOT counted as parsed, so a
    file full of them fails the parsed-fraction check instead of silently
    becoming one giant turn.
    """
    utterances: List[Utterance] = []
    parsed: List[int] = []
    clock = 0.0
    for i, line in enumerate(lines):
        match = PLAIN_LINE.match(line)
        if match:
            content = match.group(2).strip()
            if not content:
                continue
            parsed.append(i)
            utterances.append(Utterance(
                speaker_id=normalise_speaker_id(match.group(1)),
                text=content,
                start_time=clock,
                end_time=clock + seconds_per_utterance,
            ))
            clock += seconds_per_utterance
        elif utterances:
            utterances[-1].text += " " + line
    return utterances, parsed


def validate_utterances(
    utterances: List[Utterance],
    path: str,
    units_total: int,
    units_parsed: int,
    unit: str,
    unparsed_examples: Optional[List[str]] = None,
    min_speakers: int = MIN_SPEAKERS,
    min_parsed_fraction: float = MIN_PARSED_FRACTION,
    max_utterance_chars: int = MAX_UTTERANCE_CHARS,
) -> Dict:
    """Run the §2.1 checks. Returns the numbers, or raises ParseError."""
    speakers = sorted({u.speaker_id for u in utterances if u.speaker_id != "UNKNOWN"})
    longest = max((len(u.text) for u in utterances), default=0)
    fraction = units_parsed / units_total if units_total else 0.0
    numbers = {
        "utterances": len(utterances),
        "speakers": len(speakers),
        "speaker_ids": speakers,
        "unknown_speaker_utterances": sum(u.speaker_id == "UNKNOWN" for u in utterances),
        f"{unit}_total": units_total,
        f"{unit}_parsed": units_parsed,
        "parsed_fraction": round(fraction, 4),
        "longest_utterance_chars": longest,
        "limits": {"min_speakers": min_speakers, "min_parsed_fraction": min_parsed_fraction,
                   "max_utterance_chars": max_utterance_chars},
        "unparsed_examples": (unparsed_examples or [])[:3],
    }
    label = unit.replace("_", " ")
    failures = []
    if not utterances:
        failures.append({"check": "no_utterances",
                         "message": f"0 speaker turns parsed from {units_total} {label}"})
    else:
        if len(speakers) < min_speakers:
            failures.append({"check": "too_few_speakers",
                             "message": f"{len(speakers)} distinct speaker(s) found, need at least "
                                        f"{min_speakers} (unlabelled turns count as UNKNOWN)"})
        if fraction < min_parsed_fraction:
            failures.append({"check": "low_parse_fraction",
                             "message": f"only {units_parsed} of {units_total} {label} "
                                        f"({100 * fraction:.0f}%) parsed as a labelled speaker turn, "
                                        f"need at least {100 * min_parsed_fraction:.0f}%"})
        if longest > max_utterance_chars:
            failures.append({"check": "utterance_too_long",
                             "message": f"an utterance is {longest} characters long, limit "
                                        f"{max_utterance_chars} (several turns merged into one?)"})
    if failures:
        raise ParseError(path, failures, numbers)
    return numbers


def parse_diarized_text(filepath: str, meeting_id: str = "", validate: bool = True,
                        min_speakers: int = MIN_SPEAKERS) -> MeetingTranscript:
    """
    Parse whisper-diarization .txt output in either the legacy timestamped
    layout or the current timestamp-less one.

    Raises ParseError (a ValueError) if no utterances are parsed, or if
    validate is on and any §2.1 check fails. Returning an empty transcript
    here is what let the format change go unnoticed: the pipeline reported
    "no triples found" and exited 0 on every real diarizer output.
    """
    # utf-8-sig strips the BOM diarize.py writes; harmless on files without one.
    text = Path(filepath).read_text(encoding="utf-8-sig")
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]

    legacy, legacy_parsed = _parse_legacy_lines(lines)
    plain, plain_parsed = _parse_plain_lines(lines)
    # Choose the layout that explains more lines. The old rule ("legacy if it
    # matched anything") silently dropped every Speaker N: line in a file with
    # a single legacy-looking line.
    if legacy and len(legacy_parsed) >= len(plain_parsed):
        utterances, parsed, synthetic_times = legacy, legacy_parsed, False
    else:
        utterances, parsed, synthetic_times = plain, plain_parsed, bool(plain)

    if not utterances:
        raise ParseError(filepath, [{
            "check": "no_utterances",
            "message": (f"No utterances parsed from {filepath}. Expected either "
                        f"'SPEAKER 00 (0:00:01 - 0:00:05): text' or 'Speaker 0: text'. "
                        f"First 200 chars: {text[:200]!r}")}],
            {"utterances": 0, "lines_total": len(lines), "lines_parsed": 0})

    if validate:
        parsed_set = set(parsed)
        validate_utterances(
            utterances, filepath, units_total=len(lines), units_parsed=len(parsed),
            unit="lines", min_speakers=min_speakers,
            unparsed_examples=[l for i, l in enumerate(lines) if i not in parsed_set])

    if synthetic_times:
        print(f"  [NOTE] {Path(filepath).name} has no timestamps "
              f"(current whisper-diarization .txt format); synthesized "
              f"{SECONDS_PER_UTTERANCE}s/turn. Use the .srt for real timings.")

    if not meeting_id:
        meeting_id = Path(filepath).stem

    duration = max((u.end_time for u in utterances), default=0.0)

    return MeetingTranscript(
        meeting_id=meeting_id,
        utterances=utterances,
        audio_file=filepath,
        duration=duration,
    )


SRT_TIME = re.compile(
    r'(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})'
)
# "[SPEAKER_00]: x", "Speaker 0: x", "Speaker  0 : x". Whitespace between the
# keyword, the number and the colon is tolerated; "Speaker  0:" (two spaces)
# used to fall through to UNKNOWN with the label left in the text.
SRT_SPEAKER = re.compile(r'^\[?(speaker[\s_]*\d+)\]?\s*:?\s*', re.IGNORECASE)


def parse_srt(filepath: str, meeting_id: str = "", validate: bool = True,
              min_speakers: int = MIN_SPEAKERS) -> MeetingTranscript:
    """
    Parse SRT subtitle files (whisper-diarization output). Speaker labels are
    embedded at the start of each cue's text ("Speaker 0: ...").

    Cues are found by their timestamp lines, not by blank lines: an SRT whose
    blank separators were lost used to parse as ONE cue holding every later
    cue's index, timestamp and text.
    """
    text = Path(filepath).read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    ts_lines = [i for i, l in enumerate(lines) if SRT_TIME.search(l)]

    utterances: List[Utterance] = []
    cues_total = cues_labelled = 0
    unlabelled: List[str] = []
    for n, i in enumerate(ts_lines):
        end = ts_lines[n + 1] if n + 1 < len(ts_lines) else len(lines)
        body = lines[i + 1:end]
        if n + 1 < len(ts_lines):
            # The next cue's index line sits just before its timestamp line.
            while body and not body[-1].strip():
                body.pop()
            if body and body[-1].strip().isdigit():
                body.pop()
        content = " ".join(l.strip() for l in body if l.strip())
        if not content:
            continue

        tm = SRT_TIME.search(lines[i])
        start = parse_timestamp(tm.group(1).replace(",", "."))
        end_t = parse_timestamp(tm.group(2).replace(",", "."))

        cues_total += 1
        speaker = "UNKNOWN"
        sp = SRT_SPEAKER.match(content)
        if sp:
            speaker = normalise_speaker_id(sp.group(1))
            content = content[sp.end():].strip()
            cues_labelled += 1
        else:
            unlabelled.append(content)

        if content:
            utterances.append(Utterance(
                speaker_id=speaker,
                text=content,
                start_time=start,
                end_time=end_t,
            ))

    if not utterances:
        raise ParseError(filepath, [{
            "check": "no_utterances",
            "message": (f"No subtitle blocks parsed from {filepath}. "
                        f"First 200 chars: {text[:200]!r}")}],
            {"utterances": 0, "subtitle_cues_total": cues_total, "subtitle_cues_parsed": 0})

    if validate:
        validate_utterances(
            utterances, filepath, units_total=cues_total, units_parsed=cues_labelled,
            unit="subtitle_cues", min_speakers=min_speakers, unparsed_examples=unlabelled)

    if not meeting_id:
        meeting_id = Path(filepath).stem

    duration = max((u.end_time for u in utterances), default=0.0)

    return MeetingTranscript(
        meeting_id=meeting_id,
        utterances=utterances,
        audio_file=filepath,
        duration=duration,
    )


def parse_transcript(
    filepath: str,
    meeting_id: str = "",
    prefer_srt: bool = True,
    validate: bool = True,
    min_speakers: int = MIN_SPEAKERS,
) -> MeetingTranscript:
    """
    Auto-detect format and parse.

    diarize.py emits a .txt and a .srt side by side for every run, and only
    the .srt carries real timings. When handed the .txt, transparently prefer
    the sibling .srt so downstream triples get true timestamps instead of
    synthesized ones. Pass prefer_srt=False to force the given file.
    """
    path = Path(filepath)
    ext = path.suffix.lower()

    if ext == ".json":
        return MeetingTranscript.load(filepath)

    if ext == ".srt":
        return parse_srt(filepath, meeting_id, validate=validate, min_speakers=min_speakers)

    if prefer_srt:
        sibling = path.with_suffix(".srt")
        if sibling.exists():
            print(f"  [NOTE] Using {sibling.name} instead of {path.name} "
                  f"(same run, but retains real timestamps).")
            return parse_srt(str(sibling), meeting_id or path.stem,
                             validate=validate, min_speakers=min_speakers)

    return parse_diarized_text(filepath, meeting_id, validate=validate, min_speakers=min_speakers)
