"""
POST /ask (TRACK_A_UI_SPEC.md §2.4, with the Gate 2 per-meeting fallback).

  1. Text-to-Cypher, through query.run_query() (the same code the CLI runs,
     read-only). Rows are traced back to the edges, and so the utterances,
     they came from.
  2. Each meeting in scope is answered one of two ways:
       cypher+chunks  the meeting has traced rows: answer from those rows plus
                      the transcript chunks their triples cite
       retrieval      the meeting has no traced rows (or Cypher failed for
                      all): embed the question, take the top 5 chunks of that
                      meeting above the similarity floor
     The response carries the mode per meeting, and a top-level mode for the
     badge: cypher+chunks (all meetings from the graph), retrieval (none),
     mixed (some of each), cypher (graph-only debug mode).
  3. Every meeting in scope is in the answer, with cited lines or as
     "no match" with a reason. Never silently dropped.

Every answer line must cite one utterance id (meeting_00N#uNNN) that was in
the material given to the model. Lines with a missing or unknown citation are
dropped before returning, and counted.

mode="cypher" (graph only, debug) answers from the rows and each row's own
source utterance, with no chunks and no retrieval. mode="retrieval" skips
Cypher.
"""
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from extractors.llm_extractor import RELATION_TYPES

from . import config, meetings

_LINE_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "cite": {"type": "string"},
    },
    "required": ["text", "cite"],
    "additionalProperties": False,
}
# Per-meeting gate (Gate 3): subject, then a verbatim quote (or "not
# mentioned"), then the lines. Key names sort in that order alphabetically as
# well, so the order holds whether the endpoint keeps or sorts properties.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "meetings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "meeting": {"type": "string"},
                    "subject": {"type": "string"},
                    "subject_quote": {"type": "string"},
                    "then_lines": {"type": "array", "items": _LINE_SCHEMA},
                },
                "required": ["meeting", "subject", "subject_quote", "then_lines"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["meetings"],
    "additionalProperties": False,
}
NOT_MENTIONED = "not mentioned"

ANSWER_SYSTEM_PROMPT = """You answer questions about college staff meetings using ONLY the material provided: facts from a knowledge graph built from the meetings, and excerpts of the meeting transcripts.

RULES:
1. Use only the provided material. Never use outside knowledge and never guess. If the material for a meeting does not answer the question, write no line for that meeting.
2. Write one line per fact. Each line is one short sentence about one meeting and states something that answers the question.
3. Every line must cite exactly one utterance id from the material, written exactly as given (for example meeting_002#u021), and that utterance must support the line. A graph fact's id is the utterance it was extracted from. Lines without a valid id are discarded.
4. When the question asks about amounts, prices, dates, counts or durations, report every specific figure in the material that answers it, with what it refers to. Keep numbers as stated.
5. Graph facts are automatically extracted and can be wrong. When a graph fact and the transcript chunk disagree, follow the chunk.
6. The transcripts come from speech recognition and contain errors in names and words. Do not invent corrections beyond the obvious.
7. CHECK THAT THE MATERIAL IS ACTUALLY ABOUT WHAT WAS ASKED. The query is
   deliberately broad, so rows often come back that match a general keyword
   without matching the actual subject. If the question asks about something
   the material does not mention, the meetings contain no record of it: write
   no line for it, not even a line about related material.
   Example: asked "what was decided about the cafeteria renovation budget"
   when the rows are all about lab and GPU budgets, there is no line to write:
   the meetings contain no discussion of a cafeteria renovation; the budget
   discussions on record concern the GPU lab upgrade. NEVER rewrite facts
   about one subject as though they were about another.
8. FOR EACH MEETING IN SCOPE, before writing any line for it, give the subject the question asks about (for example "cafeteria renovation budget"), then a short quote copied word for word from THAT meeting's material that mentions this subject. If that meeting's material does not mention the subject, the quote is exactly "not mentioned" and the meeting gets no lines. A meeting whose quote is "not mentioned", or is not copied word for word from its own material, is discarded with all its lines.

Return JSON: {"meetings": [{"meeting": "meeting_00N", "subject": "...", "subject_quote": "word-for-word text from this meeting's material, or not mentioned", "then_lines": [{"text": "...", "cite": "meeting_00N#uNNN"}]}]}"""

_MEETING_RE = re.compile(r"^meeting_\d{3}$")
_CITE_RE = re.compile(r"(meeting_\d{3})#u(\d+)")


def uref(meeting_id: str, index: int) -> str:
    return f"{meeting_id}#u{index:03d}"


# --------------------------------------------------------------- dependencies

@dataclass
class AskDeps:
    """Everything /ask touches outside this module, so tests can fake it."""
    run_query: Callable[[str], object]                      # -> query.QueryRun
    retrieve: Callable[[str, List[str], float], Dict]       # -> {meeting: {"chunks": [(id, sim)], "best_similarity"}}
    llm: Callable[[str, str], str]                          # (system, user) -> JSON text
    floor: Optional[float] = None


def default_deps() -> AskDeps:
    import query as query_mod
    from graph.neo4j_graph import KnowledgeGraph
    from . import db, retrieval

    kg = KnowledgeGraph(uri=config.NEO4J_URI, user=config.NEO4J_USER, password=config.NEO4J_PASSWORD)
    kg.driver = db.get_driver()

    def run_query(q):
        return query_mod.run_query(q, kg, verbose=False, model=config.LLM_MODEL)

    def llm(system, user):
        return query_mod.call_llm(
            system, user, model=config.LLM_MODEL, max_tokens=2000, temperature=config.ANSWER_TEMPERATURE,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "cited_answer", "strict": True, "schema": ANSWER_SCHEMA}})

    return AskDeps(run_query=run_query, retrieve=retrieval.retrieve, llm=llm, floor=config.SIMILARITY_FLOOR)


# ------------------------------------------------------------- row -> triples

def _string_values(row: Dict) -> List[str]:
    out = []
    for v in row.values():
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            out.extend(x for x in v if isinstance(x, str))
    return out


def match_rows(rows: List[Dict], triples: List[meetings.Triple]) -> List[List[meetings.Triple]]:
    """
    Tie each Cypher row back to the graph edge(s) it came from, so the row can
    cite its source utterance. Generated queries return both endpoint names,
    r.type and usually r.source_meeting (query.py prompt rules 5 and 14); a
    row matches a triple when both endpoint names appear among its values,
    and the relation / meeting agree when the row has them.
    """
    by_pair = defaultdict(list)
    for t in triples:
        by_pair[(t.subject, t.object)].append(t)
    out = []
    for row in rows:
        vals = _string_values(row)
        meeting = next((v for v in vals if _MEETING_RE.match(v)), None)
        rels = {v for v in vals if v in RELATION_TYPES}
        found, seen = [], set()
        for a in vals:
            for b in vals:
                for t in by_pair.get((a, b), []):
                    if t.triple_id in seen:
                        continue
                    if rels and t.relation not in rels:
                        continue
                    if meeting and t.meeting_id != meeting:
                        continue
                    seen.add(t.triple_id)
                    found.append(t)
        out.append(found)
    return out


# ----------------------------------------------------------------- material

def _citation(meeting_id: str, index: int, chunk_ids: List[str]) -> Dict:
    u = meetings.utterances(meeting_id)[index]
    return {"meeting_id": meeting_id, "utterance": uref(meeting_id, index), "utterance_index": index,
            "speaker": u.speaker, "speaker_id": u.speaker_id, "timestamp": meetings.fmt_ts(u.start),
            "start": u.start, "chunk_ids": chunk_ids, "quote": u.text}


def _chunk_view(c: meetings.Chunk, similarity: Optional[float], source: str) -> Dict:
    utts = meetings.utterances(c.meeting_id)[c.utterance_start:c.utterance_end]
    linked = Counter(n for t in meetings.triples(c.meeting_id) if c.chunk_id in t.chunk_ids
                     for n in (t.subject, t.object))
    return {"chunk_id": c.chunk_id, "meeting_id": c.meeting_id, "window_index": c.window_index,
            "start": c.start_ts, "end": c.end_ts,
            "start_ts": meetings.fmt_ts(c.start_ts), "end_ts": meetings.fmt_ts(c.end_ts),
            "speakers": c.speakers, "utterance_start": c.utterance_start, "utterance_end": c.utterance_end,
            "similarity": similarity, "source": source,
            "linked_entities": [n for n, _ in linked.most_common(4)],
            "utterances": [{"utterance": uref(c.meeting_id, u.index), "index": u.index, "speaker": u.speaker,
                            "timestamp": meetings.fmt_ts(u.start), "text": u.text} for u in utts]}


def _render_excerpts(chunks_by_meeting: Dict[str, List[meetings.Chunk]]) -> Tuple[str, Dict[str, List[str]]]:
    """Render each meeting's selected chunks as one de-duplicated run of
    utterance lines (windows overlap). Returns text and utterance -> chunk ids."""
    lines, owners = [], defaultdict(list)
    for m, chs in chunks_by_meeting.items():
        if not chs:
            continue
        idx = sorted({i for c in chs for i in range(c.utterance_start, c.utterance_end)})
        for c in chs:
            for i in range(c.utterance_start, c.utterance_end):
                owners[uref(m, i)].append(c.chunk_id)
        utts = meetings.utterances(m)
        lines.append(f"=== {m} ({meetings.meeting_dates().get(m, '')}), chunks "
                     + ", ".join(c.chunk_id for c in sorted(chs, key=lambda c: c.window_index)))
        prev = None
        for i in idx:
            if prev is not None and i != prev + 1:
                lines.append("   ...")
            u = utts[i]
            lines.append(f"{uref(m, i)} {meetings.fmt_ts(u.start)} {u.speaker}: {u.text}")
            prev = i
    return "\n".join(lines), owners


def _render_rows(rows: List[Dict], matches: List[List[meetings.Triple]], with_quote: bool) -> str:
    out = []
    for i, (row, ts) in enumerate(zip(rows, matches), 1):
        vals = " | ".join(f"{k}={v}" for k, v in row.items())
        if ts:
            srcs = []
            for t in ts[:3]:
                u = meetings.utterances(t.meeting_id)[t.utterance_index]
                s = f"{uref(t.meeting_id, t.utterance_index)} ({u.speaker}, {meetings.fmt_ts(u.start)})"
                if with_quote:
                    s += f' "{u.text}"'
                srcs.append(s)
            out.append(f"[R{i}] {vals}  <- extracted from {'; '.join(srcs)}")
        else:
            out.append(f"[R{i}] {vals}  <- source utterance unknown (cannot be cited)")
    return "\n".join(out)


def _parse_answer(text: str) -> List[Dict]:
    """The model's per-meeting entries: {meeting, subject, subject_quote, then_lines}."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        try:
            data = json.loads(text[a:b + 1]) if a >= 0 and b > a else {}
        except json.JSONDecodeError:
            data = {}
    entries = data.get("meetings", []) if isinstance(data, dict) else []
    return [x for x in entries if isinstance(x, dict)]


def _norm(s: str) -> str:
    """For the verbatim-quote check: case, whitespace and surrounding quote
    marks or punctuation are ignored; the words must match in order."""
    s = re.sub(r"\s+", " ", str(s)).strip().strip("\"'“”‘’`").strip(" .,;:!?…").lower()
    return s


def gate(entry: Dict, corpus: str) -> Tuple[bool, str]:
    """Per-meeting gate: the quote must be present and appear verbatim in that
    meeting's material. Returns (passed, reason if not)."""
    q = _norm(entry.get("subject_quote", ""))
    if not q or q == NOT_MENTIONED:
        return False, "subject not mentioned in this meeting's material"
    if len(q) < 4 or q not in corpus:
        return False, "quote not found word for word in this meeting's material"
    return True, ""


# ---------------------------------------------------------------------- ask

def ask(question: str, meeting_ids: Optional[List[str]] = None, mode: str = "auto",
        deps: Optional[AskDeps] = None) -> Dict:
    deps = deps or default_deps()
    scope = list(meeting_ids) if meeting_ids else list(config.FROZEN_MEETINGS)
    t0 = time.time()
    timing = {}
    resp = {"question": question, "meetings_in_scope": scope, "mode_requested": mode,
            "mode": None, "fallback_reason": None, "fallback_meetings": [], "model": config.LLM_MODEL,
            "similarity_floor": deps.floor, "top_k_per_meeting": config.TOP_K_PER_MEETING,
            "answer_temperature": config.ANSWER_TEMPERATURE,
            "cypher": None, "rows": [], "chunks": [], "retrieval_error": None}

    allowed: Dict[str, List[str]] = {}            # utterance ref -> chunk ids it sits in
    corpus: Dict[str, List[str]] = defaultdict(list)   # meeting -> the material shown for it (gate check)
    rows_text = ""
    chunks_by_meeting: Dict[str, List[meetings.Chunk]] = {}
    retrieval_info: Dict[str, Dict] = {}
    meeting_mode: Dict[str, str] = {}
    rows_meetings: set = set()
    retrieval_targets: List[str] = []

    # ---- 1. Cypher
    if mode in ("auto", "cypher"):
        tq = time.time()
        run = deps.run_query(question)
        timing["cypher_ms"] = int(1000 * (time.time() - tq))
        rows = [] if run.error else (run.rows or [])
        resp["cypher"] = {"query": run.cypher, "attempts": run.attempts, "row_count": len(rows),
                          "truncated": run.truncated, "error": run.error}
        matches = match_rows(rows, meetings.all_triples())
        cited = [(r, [t for t in ts if t.meeting_id in scope]) for r, ts in zip(rows, matches)]
        cited = [(r, ts) for r, ts in cited if ts]
        for i, (r, ts) in enumerate(zip(rows, matches), 1):
            resp["rows"].append({
                "row_id": f"R{i}", "values": r,
                "triple_ids": [t.triple_id for t in ts],
                "sources": [_citation(t.meeting_id, t.utterance_index, t.chunk_ids) for t in ts[:3]
                            if t.meeting_id in scope]})
        if run.error:
            resp["fallback_reason"] = "cypher_error"
        elif not rows:
            resp["fallback_reason"] = "zero_rows"
        elif not cited:
            resp["fallback_reason"] = ("rows_outside_meeting_filter"
                                       if any(ts for ts in matches) else "rows_not_traceable_to_utterances")
        else:
            c_rows = [r for r, _ in cited]
            c_matches = [ts for _, ts in cited]
            rows_meetings = {t.meeting_id for ts in c_matches for t in ts}
            for ts in c_matches:
                for t in ts:
                    allowed.setdefault(uref(t.meeting_id, t.utterance_index), list(t.chunk_ids))
            rows_text = _render_rows(c_rows, c_matches, with_quote=(mode == "cypher"))
            for r, ts in zip(c_rows, c_matches):
                vals = " | ".join(f"{k}={v}" for k, v in r.items())
                for mid in {t.meeting_id for t in ts}:
                    corpus[mid] += [vals] + [str(v) for v in r.values()]
                    if mode == "cypher":     # graph-only mode shows each row's source utterance
                        corpus[mid] += [meetings.utterances(mid)[t.utterance_index].text
                                        for t in ts[:3] if t.meeting_id == mid]
            for m in rows_meetings:
                meeting_mode[m] = "cypher" if mode == "cypher" else "cypher+chunks"
            if mode == "auto":
                count = Counter(cid for ts in c_matches for t in ts for cid in t.chunk_ids)
                capped = False
                for m in scope:
                    ids = sorted([c for c in count if c.startswith(m + ":")], key=lambda c: (-count[c], c))
                    capped |= len(ids) > config.MAX_CYPHER_CHUNKS_PER_MEETING
                    chunks_by_meeting[m] = [meetings.chunk_by_id(c) for c in ids[:config.MAX_CYPHER_CHUNKS_PER_MEETING]]
                    for c in chunks_by_meeting[m]:
                        resp["chunks"].append(_chunk_view(c, None, "cited_by_rows"))
                resp["chunks_capped"] = capped
        if mode == "auto":
            # Gate 2 decision 3: any meeting without traced rows gets retrieval.
            retrieval_targets = [m for m in scope if m not in rows_meetings]
            if rows_meetings and retrieval_targets:
                resp["fallback_meetings"] = retrieval_targets
    elif mode == "retrieval":
        retrieval_targets = list(scope)

    # ---- 2. Retrieval for the meetings that need it
    if retrieval_targets:
        tr = time.time()
        try:
            retrieval_info = deps.retrieve(question, retrieval_targets, deps.floor)
        except Exception as e:                    # e.g. empty graph: no vector index
            resp["retrieval_error"] = str(e)[:300]
            retrieval_info = {m: {"chunks": [], "best_similarity": None} for m in retrieval_targets}
        timing["retrieval_ms"] = int(1000 * (time.time() - tr))
        for m in retrieval_targets:
            meeting_mode[m] = "retrieval"
            chunks_by_meeting[m] = [meetings.chunk_by_id(cid) for cid, _ in retrieval_info[m]["chunks"]]
            for cid, sim in retrieval_info[m]["chunks"]:
                resp["chunks"].append(_chunk_view(meetings.chunk_by_id(cid), sim, "retrieval"))

    # ---- top-level mode, for the badge
    modes = set(meeting_mode.values())
    if mode == "cypher":
        resp["mode"] = "cypher"
    elif modes == {"retrieval"} or not modes:
        resp["mode"] = "retrieval"
    elif "retrieval" in modes:
        resp["mode"] = "mixed"
    else:
        resp["mode"] = "cypher+chunks"

    # ---- 3. Cited answer
    excerpts_text, owners = _render_excerpts(chunks_by_meeting)
    for ref, cids in owners.items():
        allowed[ref] = sorted(set(allowed.get(ref, [])) | set(cids))
    for ref in owners:
        mid, idx = ref.split("#u")
        u = meetings.utterances(mid)[int(idx)]
        corpus[mid] += [u.text, f"{u.speaker}: {u.text}"]
    corpus_norm = {m: "\n".join(re.sub(r"\s+", " ", p).lower() for p in parts) for m, parts in corpus.items()}

    lines_out: Dict[str, List[Dict]] = defaultdict(list)
    gate_info: Dict[str, Dict] = {}
    dropped = gated = 0
    if allowed:
        user = [f"Question: {question}",
                "Meetings in scope: " + ", ".join(f"{m} ({meetings.meeting_dates().get(m, '')})" for m in scope)]
        if rows_text:
            user += ["", "GRAPH FACTS (each extracted from the utterance named after the arrow):", rows_text]
        if excerpts_text:
            user += ["", "TRANSCRIPT EXCERPTS (utterance id, time, speaker: text):", excerpts_text]
        ta = time.time()
        raw = deps.llm(ANSWER_SYSTEM_PROMPT, "\n".join(user))
        timing["answer_ms"] = int(1000 * (time.time() - ta))
        seen = set()
        for entry in _parse_answer(raw):
            em = str(entry.get("meeting", "")).strip()
            lines = [ln for ln in entry.get("then_lines", []) if isinstance(ln, dict)]
            if em not in scope:
                dropped += len(lines)
                continue
            # Per-meeting gate: no verbatim mention of the subject, no lines.
            passed, why = gate(entry, corpus_norm.get(em, ""))
            gate_info[em] = {"subject": str(entry.get("subject", "")), "quote": str(entry.get("subject_quote", "")),
                             "passed": passed, "reason": why or None}
            if not passed:
                gated += len(lines)
                continue
            for ln in lines:
                text = str(ln.get("text", "")).strip()
                m = _CITE_RE.search(str(ln.get("cite", "")))
                ref = uref(m.group(1), int(m.group(2))) if m else None
                # The citation must be an utterance shown to the model, from this meeting.
                if not text or ref is None or ref not in allowed or m.group(1) != em or (text, ref) in seen:
                    dropped += 1
                    continue
                seen.add((text, ref))
                lines_out[em].append({"text": text, "citation": _citation(em, int(m.group(2)), allowed[ref])})

    # ---- 4. Every meeting in scope: answered or no match, with a reason
    per_meeting, no_match = [], []
    for m in scope:
        mm = meeting_mode.get(m, "cypher" if mode == "cypher" else "retrieval")
        ls = sorted(lines_out.get(m, []), key=lambda x: x["citation"]["start"])
        g = gate_info.get(m)
        if ls:
            per_meeting.append({"meeting_id": m, "mode": mm, "status": "answered", "reason": None,
                                "gate": g, "lines": ls})
            continue
        if g and not g["passed"]:
            reason = (f"{g['reason']} (subject: {g['subject']})" if g["subject"] else g["reason"])
        elif mm == "retrieval":
            info = retrieval_info.get(m, {})
            if resp["retrieval_error"]:
                reason = "transcript retrieval unavailable"
            elif not info.get("chunks"):
                best = info.get("best_similarity")
                reason = (f"nothing above the similarity floor (best {best:.2f} < {deps.floor})"
                          if best is not None else "no chunks for this meeting")
            else:
                reason = "retrieved excerpts did not answer the question"
        elif mm == "cypher+chunks":
            reason = "graph facts and excerpts did not answer the question"
        else:
            reason = ("no graph facts for this meeting" if m not in rows_meetings
                      else "graph facts did not answer the question")
        per_meeting.append({"meeting_id": m, "mode": mm, "status": "no_match", "reason": reason,
                            "gate": g, "lines": []})
        no_match.append(m)

    resp["answer"] = {"meetings": per_meeting, "no_match": no_match,
                      "lines_returned": sum(len(p["lines"]) for p in per_meeting),
                      "lines_dropped_uncited": dropped,
                      "lines_dropped_by_gate": gated}
    timing["total_ms"] = int(1000 * (time.time() - t0))
    resp["timing"] = timing
    return resp
