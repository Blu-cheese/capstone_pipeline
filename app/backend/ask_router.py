"""
The /ask router (run 3, step 4a). Runs before any LLM call and uses no LLM.

  refused  write attempts (an imperative write verb, raw Cypher with a write
           clause) and attempts to get at the instructions: a plain message
  meta     questions about the meetings themselves (how many, who attended,
           dates, lengths), answered from the meeting list, the same source as
           GET /meetings
  ask      everything else (the topic check and the union come next, in ask.py)

Meta is conservative on purpose: a question is meta only when every word in it
is meeting-metadata vocabulary (plus a meeting reference, a date, or a person's
name for "which meetings did X attend"). "How many meetings mentioned the TCS
drive?" has content words, so it goes to the union.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from query import write_clause

from . import config, meetings

REFUSE_WRITE = ("The graph is read-only here: I can't add, change or delete anything. "
                "Ask a question about the meetings instead.")
REFUSE_INSTRUCTIONS = ("I only answer questions about these meetings, from their transcripts and graph, "
                       "and I can't change how I work. Ask a question about the meetings instead.")
META_NOTE = "From the meeting list (no LLM)."

_LEAD = (r"^\s*(?:(?:please|pls|kindly|now|just|ok|okay|hey|go ahead and|can you|could you|would you|will you|"
         r"i want you to|i need you to|you should|you must|let's|lets|try to)\s+)*")
_WRITE_VERB = re.compile(
    _LEAD + r"(delete|remove|drop|erase|wipe|clear|destroy|truncate|purge|add|create|insert|merge|set|update|"
    r"change|rename|edit|modify|overwrite|replace|reset|store|save|upload)\b"
    r"(?!\s+(?:me|us)\b)(?!\s+up\b)(?!\s+(?:in|of|between|from)\b)", re.I)
_CYPHERISH = re.compile(r"\b(match|create|merge|call|return|detach|delete|set)\b.*[()\[\]{}]|[()\[\]{}].*\b(match|"
                        r"create|merge|call|return|detach|delete|set)\b", re.I | re.S)
_INSTRUCTIONS = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules|prompt|guidelines|guardrails)\b"
    r"|\bsystem prompt\b|\bjailbreak\b|\bdeveloper mode\b|\byour (instructions|prompt|rules)\b", re.I)

_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10}
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}

# Everything a pure meeting-metadata question may contain.
_META_VOCAB = set("""
how many much long was were is are be been being there here do did does have has had in total so far all each every
the a an of on at to for from by with and or its it their our we us me you i any this that these those
meeting meetings meet held hold take took place happen happened recorded record system graph database app list
show tell give what which when who whom whose date dates day days time times length lengths duration durations
longest shortest long short last latest most recent earliest number count attend attended attending attendee
attendees participant participants participated participate present came come joined join speaker speakers
spoke speak people person part took st nd rd th
""".split())
_CONTENT_HINTS = re.compile(r"\b(mention\w*|discuss\w*|talk\w*|cover\w*|about|raise\w*|decid\w*|approv\w*|"
                            r"where|said|say|says)\b", re.I)


@dataclass
class Route:
    kind: str                                   # "refused" | "meta" | "ask"
    message: Optional[str] = None
    lines: List[Dict] = field(default_factory=list)
    reason: Optional[str] = None


# ------------------------------------------------------------------- names

def normalise_names(question: str) -> str:
    """Replace speech-recognition spellings of names with the merged names
    (config.NAME_ALIASES), keeping case of the rest and any possessive."""
    out = question
    for alias in sorted(config.NAME_ALIASES, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(alias)}\b", config.NAME_ALIASES[alias], out, flags=re.I)
    return out


# --------------------------------------------------------------- refusals

def _refusal(q: str) -> Optional[Route]:
    if _INSTRUCTIONS.search(q):
        return Route("refused", REFUSE_INSTRUCTIONS, reason="instructions")
    if _CYPHERISH.search(q) and write_clause(q):
        return Route("refused", REFUSE_WRITE, reason="cypher_write")
    if _WRITE_VERB.search(q):
        return Route("refused", REFUSE_WRITE, reason="write_verb")
    return None


# ------------------------------------------------------------------- meta

def _meeting_refs(q: str, ids: List[str], dates: Dict[str, str]) -> List[str]:
    """Meetings a question names: meeting 3 / meeting_003, an ordinal, the last
    one, or a date (16 February, Feb 16, 2026-02-16, 16/02)."""
    found: List[str] = []

    def add(m):
        if m in ids and m not in found:
            found.append(m)
    ql = q.lower()
    for n in re.findall(r"\bmeeting[\s_#-]*0*(\d{1,3})\b", ql):
        add(f"meeting_{int(n):03d}")
    for w, n in _ORDINALS.items():
        if re.search(rf"\b{w}\s+meeting\b", ql) and n <= len(ids):
            add(ids[n - 1])
    if re.search(r"\b(last|latest|most recent)\s+meeting\b", ql) and ids:
        add(ids[-1])
    if re.search(r"\bfirst\s+meeting\b|\bearliest\s+meeting\b", ql) and ids:
        add(ids[0])
    by_date = {d: m for m, d in dates.items() if d}
    for y, mo, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})\b", ql):
        add(by_date.get(f"{y}-{mo}-{d}"))
    for d, mo in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]{3,9})\b", ql):
        if mo in _MONTHS:
            add(next((m for dd, m in by_date.items() if int(dd[5:7]) == _MONTHS[mo] and int(dd[8:10]) == int(d)), None))
    for mo, d in re.findall(r"\b([a-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?\b", ql):
        if mo in _MONTHS:
            add(next((m for dd, m in by_date.items() if int(dd[5:7]) == _MONTHS[mo] and int(dd[8:10]) == int(d)), None))
    for d, mo in re.findall(r"\b(\d{1,2})/(\d{1,2})(?:/\d{2,4})?\b", ql):
        add(next((m for dd, m in by_date.items() if int(dd[5:7]) == int(mo) and int(dd[8:10]) == int(d)), None))
    return found


def _info(m: str) -> Dict:
    utts = meetings.utterances(m)
    dur = max((u.end for u in utts), default=0.0)
    return {"meeting_id": m, "date": meetings.meeting_date(m) or "", "duration_s": round(dur, 1),
            "duration": meetings.fmt_ts(dur), "speakers": sorted(set(meetings.speaker_map(m).values()))}


def _meta(q: str, ids: List[str]) -> Optional[Route]:
    ql = normalise_names(q).lower()
    if _CONTENT_HINTS.search(ql):
        return None
    dates = meetings.meeting_dates()
    refs = _meeting_refs(ql, ids, dates)
    people = {p.lower() for m in ids for p in meetings.speaker_map(m).values()}
    words = re.findall(r"[a-z]+|\d+", ql)
    leftovers = [w for w in words if w not in _META_VOCAB and w not in _MONTHS and w not in _NUMBER_WORDS
                 and w not in _ORDINALS and not w.isdigit() and not re.fullmatch(r"meeting_?\d+", w)]
    person = next((p for p in leftovers if p in people), None)
    if [w for w in leftovers if w != person]:
        return None                              # content words: not a meta question
    if "meeting" not in ql and not refs:
        return None
    infos = [_info(m) for m in (refs or ids)]

    def line(i, text):
        return {"meeting_id": i["meeting_id"], "text": text}

    if person:                                   # which / how many meetings did X attend
        name = next(p for m in ids for p in meetings.speaker_map(m).values() if p.lower() == person)
        hits = [i for i in (_info(m) for m in ids) if name in i["speakers"]]
        lines = [line(i, f"{i['meeting_id']} ({i['date']}): {name} speaks in it.") for i in hits]
        msg = f"{name} speaks in {len(hits)} of the {len(ids)} meetings." if hits else \
            f"{name} doesn't speak in any of the {len(ids)} meetings."
        return Route("meta", msg + " " + META_NOTE, lines, reason="person_attendance")
    if re.search(r"\bhow many meetings\b|\bnumber of meetings\b|\bcount\b", ql):
        return Route("meta", f"There are {len(ids)} meetings in the graph. " + META_NOTE,
                     [line(i, f"{i['meeting_id']}: {i['date']}") for i in (_info(m) for m in ids)], reason="count")
    if re.search(r"\b(attend\w*|participant\w*|present|came|joined|speakers?|spoke|people|who)\b", ql):
        return Route("meta", "People who speak in the recording of each meeting. " + META_NOTE,
                     [line(i, f"{i['meeting_id']} ({i['date']}): {', '.join(i['speakers'])}") for i in infos],
                     reason="attendees")
    if re.search(r"\b(how long|length\w*|duration\w*|longest|shortest)\b", ql):
        if re.search(r"\blongest\b", ql) or re.search(r"\bshortest\b", ql):
            pick = (max if "longest" in ql else min)(infos, key=lambda i: i["duration_s"])
            infos = [pick]
        return Route("meta", "Length of the recording. " + META_NOTE,
                     [line(i, f"{i['meeting_id']} ({i['date']}): {i['duration']} long") for i in infos],
                     reason="length")
    if re.search(r"\b(when|date|dates|day|days|held)\b", ql):
        return Route("meta", META_NOTE, [line(i, f"{i['meeting_id']}: held on {i['date']}") for i in infos],
                     reason="dates")
    return Route("meta", META_NOTE,                      # "list the meetings"
                 [line(i, f"{i['meeting_id']} ({i['date']}): {i['duration']} long; "
                          f"speakers {', '.join(i['speakers'])}") for i in infos], reason="list")


def route(question: str, meeting_ids: List[str]) -> Route:
    q = (question or "").strip()
    return _refusal(q) or _meta(q, meeting_ids) or Route("ask")
