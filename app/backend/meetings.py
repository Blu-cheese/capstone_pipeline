"""
The frozen meetings as data: transcript, speaker map, windows (chunks) and
triples, all rebuilt from files on disk with the same code the pipeline used.

Nothing here calls an LLM or writes anywhere. The windows are rebuilt with
chunk_transcript(size 15, overlap 5) on the .srt files, and rendering them
with the speaker map reproduces every saved triple's window_text byte for
byte (checked by verify_windows(), and again by the chunk backfill).

Ids:
  chunk_id     "meeting_003:w07"   window 7 of meeting_003
  triple_id    "meeting_003:t042"  triple 42 (0-based) in output/triples_meeting_003.json
  utterance    index into the parsed .srt (0-based)
"""
import contextlib
import io
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

from preprocessing.chunking import chunk_transcript
from preprocessing.transcript_parser import parse_transcript

from . import config

_LINE = re.compile(r"^\[(.+?)\] \((\d+\.\d)s\): (.*)$")


def fmt_ts(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


@dataclass
class Utterance:
    index: int
    speaker_id: str
    speaker: str
    start: float
    end: float
    text: str


@dataclass
class Chunk:
    chunk_id: str
    meeting_id: str
    window_index: int
    utterance_start: int          # inclusive
    utterance_end: int            # exclusive
    speakers: List[str]           # names, in order of first appearance
    speaker_ids: List[str]
    start_ts: float
    end_ts: float
    text: str                     # rendered with names; == the triples' window_text
    embed_text: str               # "Name: text" lines, what MiniLM embeds


@dataclass
class Triple:
    triple_id: str
    meeting_id: str
    subject: str
    subject_type: str
    relation: str
    object: str
    object_type: str
    confidence: float
    utterance_time: float
    deadline_date: str
    chunk_ids: List[str] = field(default_factory=list)
    utterance_index: Optional[int] = None
    speaker: Optional[str] = None

    def key(self):
        """Join key to the DB edge: verified 1:1 at Gate 1."""
        return (self.subject, self.relation, self.object, self.meeting_id, round(self.utterance_time, 3))


def _parse(meeting_id: str):
    with contextlib.redirect_stdout(io.StringIO()):
        return parse_transcript(str(config.TRANSCRIPTS_DIR / f"{meeting_id}.srt"), meeting_id)


def _raw_triples(meeting_id: str) -> List[Dict]:
    return json.loads((config.TRIPLES_DIR / f"triples_{meeting_id}.json").read_text(encoding="utf-8"))


def derive_speaker_map(meeting_id: str) -> Dict[str, str]:
    """
    Recover the diarization-label -> name mapping the pipeline applied, from
    the triples' window_text alone (no LLM call). Each window_text line is
    "[Name] (12.3s): text"; the same (time, text) in the .srt gives the label.
    Raises if any label maps to two names or any line can't be placed.
    """
    t = _parse(meeting_id)
    by_key = {(f"{u.start_time:.1f}", u.text): u.speaker_id for u in t.utterances}
    votes: Dict[str, set] = {}
    for wt in {x["window_text"] for x in _raw_triples(meeting_id)}:
        for line in wt.split("\n"):
            m = _LINE.match(line)
            if not m or (m.group(2), m.group(3)) not in by_key:
                raise ValueError(f"{meeting_id}: window_text line not found in the .srt: {line[:80]!r}")
            votes.setdefault(by_key[(m.group(2), m.group(3))], set()).add(m.group(1))
    conflicts = {k: v for k, v in votes.items() if len(v) > 1}
    if conflicts:
        raise ValueError(f"{meeting_id}: speaker label maps to several names: {conflicts}")
    return {k: next(iter(v)) for k, v in sorted(votes.items())}


@lru_cache(maxsize=None)
def speaker_maps() -> Dict[str, Dict[str, str]]:
    data = json.loads(config.SPEAKER_MAPS.read_text(encoding="utf-8"))
    return data["maps"]


@lru_cache(maxsize=None)
def utterances(meeting_id: str) -> List[Utterance]:
    smap = speaker_maps().get(meeting_id, {})
    return [Utterance(i, u.speaker_id, smap.get(u.speaker_id, u.speaker_id), u.start_time, u.end_time, u.text)
            for i, u in enumerate(_parse(meeting_id).utterances)]


@lru_cache(maxsize=None)
def chunks(meeting_id: str) -> List[Chunk]:
    t = _parse(meeting_id)
    index_of = {id(u): i for i, u in enumerate(t.utterances)}
    smap = speaker_maps().get(meeting_id, {})
    out = []
    for w in chunk_transcript(t, config.WINDOW_SIZE, config.WINDOW_OVERLAP):
        names = list(OrderedDict.fromkeys(smap.get(u.speaker_id, u.speaker_id) for u in w.utterances))
        ids = list(OrderedDict.fromkeys(u.speaker_id for u in w.utterances))
        text = "\n".join(f"[{smap.get(u.speaker_id, u.speaker_id)}] ({u.start_time:.1f}s): {u.text}"
                         for u in w.utterances)
        embed_text = "\n".join(f"{smap.get(u.speaker_id, u.speaker_id)}: {u.text}" for u in w.utterances)
        out.append(Chunk(
            chunk_id=f"{meeting_id}:w{w.window_id:02d}", meeting_id=meeting_id, window_index=w.window_id,
            utterance_start=index_of[id(w.utterances[0])], utterance_end=index_of[id(w.utterances[-1])] + 1,
            speakers=names, speaker_ids=ids,
            start_ts=w.utterances[0].start_time, end_ts=w.utterances[-1].end_time,
            text=text, embed_text=embed_text))
    return out


@lru_cache(maxsize=None)
def triples(meeting_id: str) -> List[Triple]:
    """The meeting's triples from the frozen file, each with the chunk it came
    from and the utterance (speaker, time) it cites."""
    by_text = {c.text: c.chunk_id for c in chunks(meeting_id)}
    utts = utterances(meeting_id)
    by_time: Dict[str, List[int]] = {}
    for u in utts:
        by_time.setdefault(f"{u.start:.1f}", []).append(u.index)
    out = []
    for i, x in enumerate(_raw_triples(meeting_id)):
        cid = by_text.get(x["window_text"])
        cands = by_time.get(f"{float(x['timestamp']):.1f}", [])
        if cid:  # prefer the utterance inside the cited window
            ch = next(c for c in chunks(meeting_id) if c.chunk_id == cid)
            cands = [k for k in cands if ch.utterance_start <= k < ch.utterance_end] or cands
        uidx = cands[0] if len(cands) == 1 else None
        out.append(Triple(
            triple_id=f"{meeting_id}:t{i:03d}", meeting_id=meeting_id,
            subject=x["subject"], subject_type=x.get("subject_type", ""),
            relation=x["relation"], object=x["object"], object_type=x.get("object_type", ""),
            confidence=float(x.get("confidence", 0.0)), utterance_time=float(x["timestamp"]),
            deadline_date=x.get("deadline_date", "") or "",
            chunk_ids=[cid] if cid else [], utterance_index=uidx,
            speaker=utts[uidx].speaker if uidx is not None else None))
    return out


def all_triples() -> List[Triple]:
    return [t for m in config.FROZEN_MEETINGS for t in triples(m)]


def triple_by_id(triple_id: str) -> Optional[Triple]:
    m = triple_id.split(":")[0]
    if m not in config.FROZEN_MEETINGS:
        return None
    return next((t for t in triples(m) if t.triple_id == triple_id), None)


def chunk_by_id(chunk_id: str) -> Optional[Chunk]:
    m = chunk_id.split(":")[0]
    if m not in config.FROZEN_MEETINGS:
        return None
    return next((c for c in chunks(m) if c.chunk_id == chunk_id), None)


def verify_windows() -> Dict[str, Dict]:
    """Every triple must map to exactly one rebuilt window and one utterance."""
    report = {}
    for m in config.FROZEN_MEETINGS:
        ts = triples(m)
        report[m] = {
            "windows": len(chunks(m)),
            "triples": len(ts),
            "window_matched": sum(bool(t.chunk_ids) for t in ts),
            "utterance_matched": sum(t.utterance_index is not None for t in ts),
            "windows_without_triples": sorted({c.chunk_id for c in chunks(m)} - {t.chunk_ids[0] for t in ts if t.chunk_ids}),
        }
    return report


@lru_cache(maxsize=None)
def parse_check(meeting_id: str) -> Dict:
    """Run the §2.1 parse checks on the meeting's transcript (for the tracker's warning slot)."""
    from preprocessing.transcript_parser import ParseError
    try:
        t = _parse(meeting_id)
        return {"meeting_id": meeting_id, "passed": True, "utterances": len(t.utterances),
                "speakers": len({u.speaker_id for u in t.utterances}), "message": None}
    except ParseError as e:
        d = e.to_dict()
        return {"meeting_id": meeting_id, "passed": False, "utterances": d["numbers"].get("utterances", 0),
                "speakers": d["numbers"].get("speakers", 0), "message": d["message"]}


@lru_cache(maxsize=None)
def meeting_dates() -> Dict[str, str]:
    raw = json.loads(config.MEETING_DATES.read_text(encoding="utf-8"))
    return {k: v["date"] for k, v in raw.items() if isinstance(v, dict) and "date" in v}


@lru_cache(maxsize=None)
def extraction_model() -> str:
    return json.loads(config.ADHERENCE.read_text(encoding="utf-8")).get("model", "")
