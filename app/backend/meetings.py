"""
The frozen meetings as data: transcript, speaker map, windows (chunks) and
triples, all rebuilt from files on disk with the same code the pipeline used.

Nothing here calls an LLM or writes anywhere. The windows are rebuilt with
chunk_transcript(size 15, overlap 5) on the .srt files, and rendering them
with the speaker map reproduces every saved triple's window_text byte for
byte (checked by verify_windows(), and again by the chunk backfill).

New and reprocessed meetings (run 1 Phase 3) are read the same way from
their own folder, results/track_a/meetings/<graph>/<meeting_id>/ (graph is
"measured" or "demo"), written by the upload job: meeting.json, transcript.srt
or .txt, speaker_map.json, triples.json. Which meetings exist is what the live
graph holds; a meeting's files come from its folder if it has one, else from
the frozen files. The folder is per graph, so a meeting reprocessed on the
demo copy never shows while the measured graph is live.

Ids:
  chunk_id     "meeting_003:w07"   window 7 of meeting_003
  triple_id    "meeting_003:t042"  triple 42 (0-based) in output/triples_meeting_003.json
               "meeting_006:n042"  triple 42 in a folder meeting's triples.json ("n", so
                                   it can never be mistaken for a frozen, labelled triple)
  utterance    index into the parsed .srt (0-based)
"""
import contextlib
import io
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from preprocessing.chunking import chunk_transcript
from preprocessing.transcript_parser import parse_transcript

from . import config, db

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


# ---------------------------------------------------------------- registry

def graph_key() -> str:
    return "demo" if config.GRAPH_NAME == "demo copy" else "measured"


def folder(meeting_id: str) -> Path:
    return config.MEETINGS_DIR / graph_key() / meeting_id


def manifest(meeting_id: str) -> Optional[Dict]:
    p = folder(meeting_id) / "meeting.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def source(meeting_id: str) -> Optional[str]:
    """'folder' (written by the upload job for the live graph), 'frozen', or None."""
    if manifest(meeting_id) is not None:
        return "folder"
    if meeting_id in config.FROZEN_MEETINGS:
        return "frozen"
    return None


_ids = {"at": 0.0, "ids": None}
_IDS_TTL_S = 5.0


def graph_meeting_ids() -> Optional[List[str]]:
    """Meeting ids with at least one :RELATION edge in the live graph (cached
    for 5 s). None if Neo4j can't be reached."""
    now = time.time()
    if _ids["ids"] is not None and now - _ids["at"] < _IDS_TTL_S:
        return _ids["ids"]
    try:
        rows = db.read("MATCH (:Entity)-[r:RELATION]->(:Entity) RETURN DISTINCT r.source_meeting AS m")
    except Exception:
        return None
    _ids.update(at=now, ids=sorted(r["m"] for r in rows if r["m"]))
    return _ids["ids"]


def meeting_ids() -> List[str]:
    """Meetings in the live graph that have files to show, by date. If Neo4j is
    down, the frozen meetings (their files are on disk), so the meeting view
    still works."""
    in_graph = graph_meeting_ids()
    cands = list(config.FROZEN_MEETINGS) if in_graph is None else in_graph
    return sorted((m for m in cands if source(m)), key=lambda m: (meeting_date(m) or "9999", m))


def invalidate() -> None:
    """Forget every cached meeting (after a job writes or replaces one)."""
    _ids.update(at=0.0, ids=None)
    for f in (_utterances, _chunks, _triples, speaker_maps, _frozen_dates, extraction_model, parse_check):
        f.cache_clear()


def _transcript_path(meeting_id: str, src: str) -> Path:
    if src == "folder":
        return folder(meeting_id) / manifest(meeting_id)["transcript_file"]
    return config.TRANSCRIPTS_DIR / f"{meeting_id}.srt"


def _parse(meeting_id: str, src: Optional[str] = None):
    src = src or source(meeting_id) or "frozen"
    with contextlib.redirect_stdout(io.StringIO()):
        return parse_transcript(str(_transcript_path(meeting_id, src)), meeting_id)


def _raw_triples(meeting_id: str, src: Optional[str] = None) -> List[Dict]:
    src = src or source(meeting_id) or "frozen"
    p = folder(meeting_id) / "triples.json" if src == "folder" else config.TRIPLES_DIR / f"triples_{meeting_id}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def speaker_map(meeting_id: str, src: Optional[str] = None) -> Dict[str, str]:
    src = src or source(meeting_id) or "frozen"
    if src == "folder":
        return json.loads((folder(meeting_id) / "speaker_map.json").read_text(encoding="utf-8"))
    return speaker_maps().get(meeting_id, {})


def meeting_date(meeting_id: str) -> Optional[str]:
    m = manifest(meeting_id)
    if m is not None:
        return m.get("date") or None
    return _frozen_dates().get(meeting_id)


def model_of(meeting_id: str) -> str:
    m = manifest(meeting_id)
    return (m.get("model") or "") if m is not None else extraction_model()


def derive_speaker_map(meeting_id: str) -> Dict[str, str]:
    """
    Recover the diarization-label -> name mapping the pipeline applied, from
    the triples' window_text alone (no LLM call). Each window_text line is
    "[Name] (12.3s): text"; the same (time, text) in the .srt gives the label.
    Raises if any label maps to two names or any line can't be placed.
    """
    t = _parse(meeting_id, "frozen")
    by_key = {(f"{u.start_time:.1f}", u.text): u.speaker_id for u in t.utterances}
    votes: Dict[str, set] = {}
    for wt in {x["window_text"] for x in _raw_triples(meeting_id, "frozen")}:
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


def utterances(meeting_id: str) -> List[Utterance]:
    return _utterances(meeting_id, source(meeting_id) or "frozen")


@lru_cache(maxsize=None)
def _utterances(meeting_id: str, src: str) -> List[Utterance]:
    smap = speaker_map(meeting_id, src)
    return [Utterance(i, u.speaker_id, smap.get(u.speaker_id, u.speaker_id), u.start_time, u.end_time, u.text)
            for i, u in enumerate(_parse(meeting_id, src).utterances)]


def chunks(meeting_id: str) -> List[Chunk]:
    return _chunks(meeting_id, source(meeting_id) or "frozen")


@lru_cache(maxsize=None)
def _chunks(meeting_id: str, src: str) -> List[Chunk]:
    return build_chunks(meeting_id, _parse(meeting_id, src), speaker_map(meeting_id, src))


def build_chunks(meeting_id: str, t, smap: Dict[str, str]) -> List[Chunk]:
    """Windows of a parsed transcript (original diarization labels) rendered
    with a speaker map. The upload job builds a new meeting's chunks with
    this, so they match what the app later reads back."""
    index_of = {id(u): i for i, u in enumerate(t.utterances)}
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


def triples(meeting_id: str) -> List[Triple]:
    return _triples(meeting_id, source(meeting_id) or "frozen")


def frozen_triples(meeting_id: str) -> List[Triple]:
    """Always the frozen file's triples (labels and the label sample use these)."""
    return _triples(meeting_id, "frozen")


@lru_cache(maxsize=None)
def _triples(meeting_id: str, src: str) -> List[Triple]:
    """The meeting's triples from its file, each with the chunk it came
    from and the utterance (speaker, time) it cites."""
    return build_triples(meeting_id, _raw_triples(meeting_id, src), _chunks(meeting_id, src),
                         _utterances(meeting_id, src), "t" if src == "frozen" else "n")


def build_triples(meeting_id: str, raw: List[Dict], meeting_chunks: List[Chunk],
                  utts: List[Utterance], prefix: str) -> List[Triple]:
    """Saved triple dicts joined to their window (by window_text) and their
    utterance (by time)."""
    by_text = {c.text: c.chunk_id for c in meeting_chunks}
    by_time: Dict[str, List[int]] = {}
    for u in utts:
        by_time.setdefault(f"{u.start:.1f}", []).append(u.index)
    out = []
    for i, x in enumerate(raw):
        cid = by_text.get(x.get("window_text") or "")
        cands = by_time.get(f"{float(x['timestamp']):.1f}", [])
        if cid:  # prefer the utterance inside the cited window
            ch = next(c for c in meeting_chunks if c.chunk_id == cid)
            cands = [k for k in cands if ch.utterance_start <= k < ch.utterance_end] or cands
        uidx = cands[0] if len(cands) == 1 else None
        if not cid and uidx is not None:
            # No window_text (an extractor that doesn't record it): the first
            # window holding the cited utterance. Frozen triples never get here.
            cid = next((c.chunk_id for c in meeting_chunks if c.utterance_start <= uidx < c.utterance_end), None)
        out.append(Triple(
            triple_id=f"{meeting_id}:{prefix}{i:03d}", meeting_id=meeting_id,
            subject=x["subject"], subject_type=x.get("subject_type", ""),
            relation=x["relation"], object=x["object"], object_type=x.get("object_type", ""),
            confidence=float(x.get("confidence", 0.0)), utterance_time=float(x["timestamp"]),
            deadline_date=x.get("deadline_date", "") or "",
            chunk_ids=[cid] if cid else [], utterance_index=uidx,
            speaker=utts[uidx].speaker if uidx is not None else None))
    return out


def all_triples() -> List[Triple]:
    return [t for m in meeting_ids() for t in triples(m)]


def triple_by_id(triple_id: str) -> Optional[Triple]:
    m = triple_id.split(":")[0]
    if source(m) is None:
        return None
    return next((t for t in triples(m) if t.triple_id == triple_id), None)


def frozen_triple_by_id(triple_id: str) -> Optional[Triple]:
    """Only the frozen meetings' triples: the only ones that can be labelled."""
    m = triple_id.split(":")[0]
    if m not in config.FROZEN_MEETINGS:
        return None
    return next((t for t in frozen_triples(m) if t.triple_id == triple_id), None)


def chunk_by_id(chunk_id: str) -> Optional[Chunk]:
    m = chunk_id.split(":")[0]
    if source(m) is None:
        return None
    return next((c for c in chunks(m) if c.chunk_id == chunk_id), None)


def verify_windows() -> Dict[str, Dict]:
    """Every triple must map to exactly one rebuilt window and one utterance."""
    report = {}
    for m in config.FROZEN_MEETINGS:
        ts = frozen_triples(m)
        report[m] = {
            "windows": len(_chunks(m, "frozen")),
            "triples": len(ts),
            "window_matched": sum(bool(t.chunk_ids) for t in ts),
            "utterance_matched": sum(t.utterance_index is not None for t in ts),
            "windows_without_triples": sorted({c.chunk_id for c in _chunks(m, "frozen")} - {t.chunk_ids[0] for t in ts if t.chunk_ids}),
        }
    return report


@lru_cache(maxsize=None)
def parse_check(meeting_id: str) -> Dict:
    """Run the §2.1 parse checks on the meeting's transcript (for the tracker's warning slot)."""
    from preprocessing.transcript_parser import ParseError
    try:
        t = _parse(meeting_id, "frozen")
        return {"meeting_id": meeting_id, "passed": True, "utterances": len(t.utterances),
                "speakers": len({u.speaker_id for u in t.utterances}), "message": None}
    except ParseError as e:
        d = e.to_dict()
        return {"meeting_id": meeting_id, "passed": False, "utterances": d["numbers"].get("utterances", 0),
                "speakers": d["numbers"].get("speakers", 0), "message": d["message"]}


@lru_cache(maxsize=None)
def _frozen_dates() -> Dict[str, str]:
    raw = json.loads(config.MEETING_DATES.read_text(encoding="utf-8"))
    return {k: v["date"] for k, v in raw.items() if isinstance(v, dict) and "date" in v}


def meeting_dates() -> Dict[str, str]:
    """Dates of the frozen meetings (data/meeting_dates.json) plus the live
    graph's folder meetings (their meeting.json)."""
    out = dict(_frozen_dates())
    for m in meeting_ids():
        d = meeting_date(m)
        if d:
            out[m] = d
    return out


@lru_cache(maxsize=None)
def extraction_model() -> str:
    return json.loads(config.ADHERENCE.read_text(encoding="utf-8")).get("model", "")
