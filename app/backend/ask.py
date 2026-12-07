"""
POST /ask (run 3 of TRACK_A_UI_FINAL.md: robust to the panel's own questions).

  1. Router, before any LLM call (ask_router.py):
       write attempts   refused with a plain message (imperative write verbs,
                        raw Cypher with a write clause, prompt-injection phrases)
       meta questions   meeting count, attendees, dates, lengths: answered from
                        the meeting list, no LLM
  2. Every other question, in parallel, each stage with its own timeout:
       topic check      one cheap Flash-Lite call: about the meetings, or off
                        topic ("I can only answer from these meetings")
       graph            read-only text-to-Cypher (query.run_query; writes are
                        rejected before they run) on the question with ASR
                        spellings of names mapped to the merged names, using
                        the run 3 prompt (real schema, Gate 1 tuning examples)
       transcript       the top chunks per meeting above the similarity floor,
                        plus the top chunks overall above the floor
     A Cypher error, a retrieval error or a stage timeout doesn't fail the
     question: it carries on with whatever came back, and says so.
  3. One answer call gets the traced graph rows plus the chunks (the rows' own
     chunks and the retrieved ones). For each meeting it first says whether
     that meeting's material addresses the question's subject at all (the
     relevance gate); a meeting that doesn't is no match and gets no lines.
     Every line must cite one utterance from the material; uncited lines are
     dropped. Meetings come in date order. Nothing left: "No answer in these
     meetings", listing the meetings searched.
  4. mode says what contributed: graph+transcript, graph, transcript (by what
     the kept lines cite), meta, refused or none.

Debug modes force one path: mode="cypher" (Graph only) answers from the rows
and their own source utterances; mode="retrieval" (Transcript only) skips
Cypher. Both keep the write refusal; neither runs the meta or topic routes.

The answer rule is unchanged from Gate 2: use only the given rows and chunks,
cite every line, drop uncited lines.
"""
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from extractors.llm_extractor import RELATION_TYPES

from . import ask_router, config, meetings

ANSWER_SCHEMA = {
    "type": "object",
    # Key names sort in the order the model should fill them in (in case it orders
    # keys alphabetically): the subject asked about, then per meeting the id, a few
    # words on what its material says about that subject, the verdict, the lines.
    "properties": {
        "asked_subject": {"type": "string"},
        "meetings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "meeting": {"type": "string"},
                    "notes": {"type": "string"},
                    "on_subject": {"type": "boolean"},
                    "statements": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"cite": {"type": "string"}, "text": {"type": "string"}},
                            "required": ["cite", "text"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["meeting", "notes", "on_subject", "statements"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["asked_subject", "meetings"],
    "additionalProperties": False,
}

ANSWER_SYSTEM_PROMPT = """You answer questions about college staff meetings using ONLY the material provided: facts from a knowledge graph built from the meetings, and excerpts of the meeting transcripts.

First write "asked_subject": the specific thing the question asks about, in a few words. It is the thing itself, not the kind of fact wanted: for "how much did X cost" or "when is X due", the subject is X.
Then, for EACH meeting listed under "Meetings searched", in that order, return one object:
- "meeting": the meeting id.
- "notes": quote, in double quotes and exactly as written, the few words (at most 12) in THIS meeting's material that name the asked subject, another name for it, or a part of it. Write "none" if no words in this meeting's material name it. Words that only match the kind of fact asked for (a price, a date, a budget, a deadline, a person, a room) do not count: a price of something else is not a price of the subject.
- "on_subject": true only if "notes" quotes such words.
- "statements": only if on_subject is true, the lines that answer the question from this meeting's material, at most 5 (at most 20 across all meetings), the most informative first; otherwise an empty list.

RULES for statements:
1. Use only the provided material. Never use outside knowledge and never guess.
2. One statement per fact: one short sentence that answers the question.
3. Every statement cites exactly one utterance id from the material, written exactly as given (for example meeting_002#u021), and that utterance must support it. A graph fact's id is the utterance it was extracted from. Statements without a valid id are discarded.
4. When the question asks about amounts, prices, dates, counts or durations, give every specific figure in this meeting's material about the subject, each as its own statement with what it refers to. For amounts this includes quotes, totals, approved budgets, orders, plans and actual spending. A figure stated again in another role (first quoted, then approved, ordered, planned or spent) is a separate statement. Keep numbers as stated.
5. Graph facts are automatically extracted and can be wrong. When a graph fact and the transcript disagree, follow the transcript.
6. The transcripts come from speech recognition and contain errors in names and words. Do not invent corrections beyond the obvious.

Return JSON: {"asked_subject": "...", "meetings": [{"meeting": "meeting_00N", "notes": "...", "on_subject": true, "statements": [{"cite": "meeting_00N#uNNN", "text": "..."}]}]}"""

TOPIC_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": ["meetings", "off_topic"]}},
    "required": ["kind"],
    "additionalProperties": False,
}

TOPIC_SYSTEM_PROMPT = """You route questions for an assistant that can ONLY answer from the transcripts of a college department's staff meetings (courses, labs, purchases, budgets, deadlines, events, people's tasks, decisions).

Reply "meetings" if the question asks what was said, decided, planned, assigned, approved, scheduled or reported in such meetings, or who did so, even if these particular meetings may not have covered it.
Reply "off_topic" if it asks for general knowledge or a definition, current events, the weather, sports, opinions, jokes, poems or other creative writing, or anything else that no meeting transcript could answer.
A question asking what something is, what a term means, or how something works in general is "off_topic", even if that thing came up in the meetings. A question asking what the meetings said, decided, planned or spent about it is "meetings".
Examples: "What does RAM stand for?" -> off_topic. "How do neural networks learn?" -> off_topic. "What is the assessment scheme of the NLP course?" -> meetings. "How much will the new library cost?" -> meetings.
When unsure, reply "meetings"."""

_CITE_RE = re.compile(r"(meeting_\d{3})#u(\d+)")
_MEETING_RE = re.compile(r"^meeting_\d{3}$")


def uref(meeting_id: str, index: int) -> str:
    return f"{meeting_id}#u{index:03d}"


# --------------------------------------------------------------- dependencies

@dataclass
class AskDeps:
    """Everything /ask touches outside this module, so tests can fake it."""
    run_query: Callable[[str], object]                       # question -> query.QueryRun
    rank: Callable[[str, List[str]], Dict[str, List[Tuple[str, float]]]]   # every chunk, by cosine, per meeting
    llm: Callable[[str, str], str]                           # (system, user) -> answer JSON text
    topic: Callable[[str], str]                              # question -> "meetings" | "off_topic"
    floor: Optional[float] = None
    timeouts: Dict[str, float] = field(default_factory=lambda: dict(config.ASK_TIMEOUTS_S))


def default_deps() -> AskDeps:
    import query as query_mod
    from graph.neo4j_graph import KnowledgeGraph
    from . import cypher_prompt, db, retrieval

    kg = KnowledgeGraph(uri=config.NEO4J_URI, user=config.NEO4J_USER, password=config.NEO4J_PASSWORD)
    kg.driver = db.get_driver()
    t = config.ASK_TIMEOUTS_S

    def run_query(q):
        config.llm_guard("Cypher generation")
        return query_mod.run_query(q, kg, verbose=False, model=config.LLM_MODEL,
                                   cypher_prompt=cypher_prompt.system_prompt(), schema=cypher_prompt.schema(),
                                   timeout=t["llm_call"], max_retries=2)

    def llm(system, user):
        config.llm_guard("answer")
        return query_mod.call_llm(
            system, user, model=config.LLM_MODEL, max_tokens=4096, temperature=config.ANSWER_TEMPERATURE,
            timeout=t["answer"], max_retries=2,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "cited_answer", "strict": True, "schema": ANSWER_SCHEMA}})

    def topic(q):
        config.llm_guard("topic check")
        # max_tokens must leave room for the JSON's formatting: at 20 the reply was
        # cut off mid-word ('{"kind": "off_topic') and every question parsed as "meetings".
        raw = query_mod.call_llm(
            TOPIC_SYSTEM_PROMPT, q, model=config.LLM_MODEL, max_tokens=200, temperature=0.0,
            timeout=t["topic"], max_retries=1,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "topic", "strict": True, "schema": TOPIC_SCHEMA}})
        try:
            return "off_topic" if json.loads(raw).get("kind") == "off_topic" else "meetings"
        except (json.JSONDecodeError, AttributeError):
            return "off_topic" if "off_topic" in (raw or "") else "meetings"

    return AskDeps(run_query=run_query, rank=retrieval.similarities, llm=llm, topic=topic,
                   floor=config.SIMILARITY_FLOOR)


# Stage threads. A stage that runs past its timeout is abandoned (its thread
# finishes in the background, bounded by its own HTTP timeout); the question
# carries on without it.
_POOL = ThreadPoolExecutor(max_workers=12, thread_name_prefix="ask")


def _wait(fut, deadline: float):
    try:
        return "ok", fut.result(timeout=max(0.0, deadline - time.time())), None
    except FuturesTimeout:
        return "timeout", None, None
    except Exception as e:                        # the stage's own failure, never the question's
        return "error", None, f"{type(e).__name__}: {str(e)[:240]}"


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
    cite its source utterance. A row matches a triple when both endpoint names
    appear among its values, and the relation / meeting agree when the row has them.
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


def _render_by_meeting(scope: List[str], cited: List[Tuple[Dict, List[meetings.Triple]]],
                       chunks_by_meeting: Dict[str, List[meetings.Chunk]], with_quote: bool
                       ) -> Tuple[str, Dict[str, List[str]], Dict[str, str]]:
    """The material, one block per meeting in date order: its graph facts (each
    row under every meeting it was extracted from) and its transcript excerpts
    as one de-duplicated run of utterance lines (windows overlap). Returns the
    text, utterance -> chunk ids, and each meeting's material normalised for the
    relevance gate's evidence check."""
    dates = meetings.meeting_dates()
    owners: Dict[str, List[str]] = defaultdict(list)
    norm: Dict[str, str] = {}
    out: List[str] = []
    for m in scope:
        facts = []
        for i, (row, ts) in enumerate(cited, 1):
            mts = [t for t in ts if t.meeting_id == m]
            if not mts:
                continue
            vals = " | ".join(f"{k}={v}" for k, v in row.items())
            srcs = []
            for t in mts[:3]:
                u = meetings.utterances(m)[t.utterance_index]
                src = f"{uref(m, t.utterance_index)} ({u.speaker}, {meetings.fmt_ts(u.start)})"
                if with_quote:
                    src += f' "{u.text}"'
                srcs.append(src)
            facts.append(f"[R{i}] {vals}  <- extracted from {'; '.join(srcs)}")
        chs = chunks_by_meeting.get(m) or []
        trans = []
        if chs:
            utts = meetings.utterances(m)
            prev = None
            for i in sorted({i for c in chs for i in range(c.utterance_start, c.utterance_end)}):
                if prev is not None and i != prev + 1:
                    trans.append("   ...")
                u = utts[i]
                trans.append(f"{uref(m, i)} {meetings.fmt_ts(u.start)} {u.speaker}: {u.text}")
                prev = i
            for c in chs:
                for i in range(c.utterance_start, c.utterance_end):
                    owners[uref(m, i)].append(c.chunk_id)
        block = []
        if facts:
            block += ["GRAPH FACTS:"] + facts
        if trans:
            block += ["TRANSCRIPT (chunks " + ", ".join(c.chunk_id for c in sorted(chs, key=lambda c: c.window_index))
                      + "):"] + trans
        norm[m] = _norm(" ".join(block))
        out += [f"=== {m} ({dates.get(m, '')}) ==="] + (block or ["(no material from this meeting)"]) + [""]
    return "\n".join(out).rstrip(), owners, norm


def _parse_answer(text: str) -> Optional[List[Dict]]:
    """The model's per-meeting objects ({"meetings": [...]}), or None when the
    reply can't be read (cut off at the token limit, or another shape): the
    caller reports a failed answer step, never "No answer". Nothing can skip
    the relevance gate."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        a, b = (text or "").find("{"), (text or "").rfind("}")
        try:
            data = json.loads(text[a:b + 1]) if a >= 0 and b > a else {}
        except json.JSONDecodeError:
            data = {}
    if not isinstance(data, dict) or not isinstance(data.get("meetings"), list):
        return None
    return [x for x in data["meetings"] if isinstance(x, dict)]


# ------------------------------------------------------------ relevance gate

_QUOTE_RE = re.compile(r'"([^"]{2,120})"|\u201c([^\u201d]{2,120})\u201d')


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


# Words that say what kind of fact is wanted, or are shared by many things. A
# quote doesn't show the material is about the subject just by sharing one of these.
_GENERIC = set("""budget budgets cost costs price prices amount amounts money lakh lakhs rupee rupees deadline
deadlines date dates time day days lab labs website websites plan plans decision decisions decided meeting meetings
thing things item items new old the and for with about what who when where how much many any this that these
those from into was were are has have had will would should could
summarise summarize summary overview describe explain tell list show give update status happening going know
latest everything anything something""".split())


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _content_words(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2 and w not in _GENERIC}


# Speech recognition spellings and number words, mapped to one form before the
# evidence check compares words (GPU fix, Dec 7): the transcripts have "1.9 locks"
# for "1.9 lakhs", and the scripts spell numbers in words where the ASR wrote digits.
_ASR_WORDS = {"lock": "lakh", "locks": "lakh", "lac": "lakh", "lacs": "lakh", "lakhs": "lakh"}
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_NUMBER_WORDS.update({"twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
                      "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "000"})


def _canon(w: str) -> str:
    return _stem(_ASR_WORDS.get(w, _NUMBER_WORDS.get(w, w)))


def _evidence_in(notes: str, material: str) -> bool:
    """Some phrase the model quoted as evidence is really in that meeting's
    material: every word of one quoted fragment (of 3+ letters, singular or
    plural) occurs in the material. Quotes are split into fragments; unquoted
    notes count as one. Word-level, not verbatim: the model paraphrases
    ("NVIDIA workshops" for "NVIDIA ... GPU computing workshop"), and the check
    is there to catch invented evidence, not wording. Both sides go through
    _canon, so ASR spellings (locks / lakhs) and number words / digits
    (two / 2) match; a number word that becomes a 1- or 2-digit number is
    skipped like any short word ("phase two" vs the ASR's "phase to")."""
    quotes = [a or b for a, b in _QUOTE_RE.findall(notes or "")]
    if not quotes and notes and notes.strip().strip('"').lower() not in ("none", "nothing", "nothing about it"):
        quotes = [notes]
    have = {_canon(w) for w in material.split()}
    for q in quotes:
        for frag in re.split(r"[.,;:!?]|\band\b", q):
            words = {c for w in re.findall(r"[a-z0-9]+", frag.lower()) if len(w) > 2
                     for c in [_canon(w)] if len(c) > 2}
            if words and words <= have:
                return True
    return False


# A question that asks for an amount (a price, cost, budget, spend), and not
# for when or who. Its meetings must cite at least one utterance that states an
# amount (GPU fix, Dec 7: meeting_005 answered "What GPU prices..." with "No
# cost to us.", about a free workshop that shares the word GPU). Amounts only:
# a count question like "How many meetings mentioned X?" is answered by
# mentions, not by a number in the evidence.
_AMOUNT_Q = re.compile(r"\b(prices?|priced|pricing|costs?|costing|costed|budgets?|budgeted|how much|amounts?|"
                       r"spend|spent|spending|expenses?|expenditure)\b", re.I)
_NOT_AMOUNT_Q = re.compile(r"\b(when|deadline|due|what date|which date|who|whom)\b", re.I)
_UNIT = r"(?:lakhs?|lacs?|locks?|crores?|thousand|rupees?|rs|inr|k)\b"
_NUMW = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
         r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)")
_AMOUNT_TEXT = re.compile(
    rf"(?:₹|\brs\.?|\binr)\s*\d"                                   # Rs 500, ₹500
    rf"|\b\d[\d,]*(?:\.\d+)?\s*{_UNIT}"                                  # 1.9 locks, 18,000 rupees, 50k
    rf"|\b{_NUMW}(?:[\s-]+(?:{_NUMW}|point))*\s+{_UNIT}"                 # one point nine lakhs
    rf"|\ba\s+(?:lakh|crore|thousand)"                                   # a lakh
    rf"|\b\d{{1,3}}(?:,\d{{2,3}})+\b"                                    # 95,000 / 1,90,000
    rf"|\b(?!(?:19|20)\d\d\b)\d{{4,}}\b",                                # 95000, not a year
    re.I)


def asks_for_amount(question: str) -> bool:
    return bool(_AMOUNT_Q.search(question or "")) and not _NOT_AMOUNT_Q.search(question or "")


def has_amount(text: str) -> bool:
    return bool(_AMOUNT_TEXT.search(text or ""))


def _subject_in(material: str, subject: str) -> bool:
    """The meeting's material mentions a distinctive word of the asked subject
    (generic words like budget, cost, deadline, lab, website don't count). A
    subject with only generic words passes. This is what stops a meeting from
    answering a question about a thing it never names (a library, a hostel)
    with lines about something else that shares a word."""
    subj = _content_words(subject)
    if not subj:
        return True
    return bool(subj & {_stem(w) for w in material.split()})


# ------------------------------------------------------------------ retrieval

def select_chunks(ranked: Dict[str, List[Tuple[str, float]]], floor: float,
                  per_meeting: int, overall: int) -> Dict[str, List[Tuple[str, float]]]:
    """The top `per_meeting` chunks of each meeting at or above the floor, plus
    the top `overall` chunks across all meetings at or above the floor."""
    picked = {m: [(c, s) for c, s in rs[:per_meeting] if s >= floor] for m, rs in ranked.items()}
    pool = sorted(((s, c, m) for m, rs in ranked.items() for c, s in rs if s >= floor), reverse=True)[:overall]
    for s, c, m in pool:
        if c not in {x for x, _ in picked[m]}:
            picked[m].append((c, s))
    for m in picked:
        picked[m].sort(key=lambda x: -x[1])
    return picked


# ---------------------------------------------------------------------- ask

def _base(question: str, scope: List[str], mode: str, floor: Optional[float]) -> Dict:
    return {"question": question, "question_for_search": question, "meetings_in_scope": scope,
            "mode_requested": mode, "route": None, "mode": None, "message": None, "notices": [],
            "model": config.LLM_MODEL, "similarity_floor": floor,
            "top_k_per_meeting": config.ASK_TOP_K_PER_MEETING, "top_k_overall": config.ASK_TOP_K_OVERALL,
            "answer_temperature": config.ANSWER_TEMPERATURE,
            "stages": {}, "cypher": None, "rows": [], "chunks": [], "retrieval_error": None,
            "fallback_reason": None, "fallback_meetings": [],
            "answer": {"meetings": [], "no_match": [], "lines_returned": 0, "lines_dropped_uncited": 0,
                       "lines_dropped_irrelevant": 0, "meta_lines": [], "searched": scope}}


def ask(question: str, meeting_ids: Optional[List[str]] = None, mode: str = "auto",
        deps: Optional[AskDeps] = None) -> Dict:
    t0 = time.time()
    all_ids = meetings.meeting_ids()                      # every meeting in the live graph, by date
    scope = [m for m in all_ids if m in meeting_ids] if meeting_ids else list(all_ids)
    scope += [m for m in (meeting_ids or []) if m not in scope]
    timing: Dict[str, int] = {}

    # ---- 1. Router: no LLM, no deps needed
    route = ask_router.route(question, all_ids)
    if route.kind == "refused":
        resp = _base(question, [], mode, config.SIMILARITY_FLOOR)      # the router uses no deps
        resp.update(route="refused", mode="refused", message=route.message, refusal=route.reason)
        resp["timing"] = {"total_ms": int(1000 * (time.time() - t0))}
        return resp
    if route.kind == "meta" and mode == "auto":
        resp = _base(question, [], mode, config.SIMILARITY_FLOOR)
        resp.update(route="meta", mode="meta", message=route.message, meta_kind=route.reason)
        resp["answer"]["meta_lines"] = route.lines
        resp["answer"]["lines_returned"] = len(route.lines)
        resp["timing"] = {"total_ms": int(1000 * (time.time() - t0))}
        return resp

    deps = deps or default_deps()
    resp = _base(question, scope, mode, deps.floor)
    resp["route"] = {"auto": "union", "cypher": "graph_only", "retrieval": "transcript_only"}.get(mode, "union")
    q_search = ask_router.normalise_names(question)
    resp["question_for_search"] = q_search
    to = deps.timeouts

    # ---- 2. Stages in parallel
    started = time.time()
    fut_topic = _POOL.submit(deps.topic, question) if mode == "auto" else None
    fut_cypher = _POOL.submit(deps.run_query, q_search) if mode in ("auto", "cypher") else None
    fut_rank = _POOL.submit(deps.rank, q_search, scope) if mode in ("auto", "retrieval") else None

    if fut_topic is not None:
        st, kind, err = _wait(fut_topic, started + to["topic"])
        resp["stages"]["topic"] = {"status": st, "result": kind, "error": err,
                                   "ms": int(1000 * (time.time() - started))}
        if st == "ok" and kind == "off_topic":
            resp.update(route="off_topic", mode="none", meetings_in_scope=[],
                        message="I can only answer from these meetings: " + ", ".join(scope) + ".")
            resp["answer"]["searched"] = []
            resp["timing"] = {"total_ms": int(1000 * (time.time() - t0))}
            return resp
        if st != "ok":
            resp["notices"].append("The topic check didn't answer in time, so the question was treated as being "
                                   "about the meetings.")

    allowed: Dict[str, List[str]] = {}          # utterance ref -> chunk ids it sits in
    row_refs: set = set()                       # utterances graph rows were extracted from
    cited_pairs: List[Tuple[Dict, List[meetings.Triple]]] = []
    chunks_by_meeting: Dict[str, List[meetings.Chunk]] = {m: [] for m in scope}
    chunk_seen: set = set()
    best_sim: Dict[str, Optional[float]] = {}
    rows_meetings: set = set()

    # graph
    if fut_cypher is not None:
        st, run, err = _wait(fut_cypher, started + to["cypher"])
        timing["cypher_ms"] = int(1000 * (time.time() - started))
        if st == "ok":
            rows = [] if run.error else (run.rows or [])
            rejected = any(a.get("outcome") == "rejected_write" for a in (run.attempts or []))
            resp["cypher"] = {"query": run.cypher, "attempts": run.attempts, "row_count": len(rows),
                              "truncated": run.truncated, "error": run.error, "rejected_write": rejected}
            matches = match_rows(rows, meetings.all_triples())
            cited = [(r, [t for t in ts if t.meeting_id in scope]) for r, ts in zip(rows, matches)]
            cited = [(r, ts) for r, ts in cited if ts]
            for i, (r, ts) in enumerate(zip(rows, matches), 1):
                resp["rows"].append({"row_id": f"R{i}", "values": r, "triple_ids": [t.triple_id for t in ts],
                                     "sources": [_citation(t.meeting_id, t.utterance_index, t.chunk_ids)
                                                 for t in ts[:3] if t.meeting_id in scope]})
            if run.error:
                resp["stages"]["cypher"] = {"status": "rejected" if rejected else "error", "error": run.error}
                resp["fallback_reason"] = "write_rejected" if rejected else "cypher_error"
                resp["notices"].append("The question's graph query was rejected (the graph is read-only); "
                                       "answered from the transcript only." if rejected else
                                       "The graph query failed; answered from the transcript only.")
            else:
                resp["stages"]["cypher"] = {"status": "ok", "rows": len(rows), "traced": len(cited)}
                if not rows:
                    resp["fallback_reason"] = "zero_rows"
                elif not cited:
                    resp["fallback_reason"] = ("rows_outside_meeting_filter" if any(matches)
                                               else "rows_not_traceable_to_utterances")
            if cited:
                c_rows, c_matches = [r for r, _ in cited], [ts for _, ts in cited]
                rows_meetings = {t.meeting_id for ts in c_matches for t in ts}
                for ts in c_matches:
                    for t in ts:
                        ref = uref(t.meeting_id, t.utterance_index)
                        allowed.setdefault(ref, list(t.chunk_ids))
                        row_refs.add(ref)
                cited_pairs = list(zip(c_rows, c_matches))
                if mode == "auto":                         # the rows' own chunks, most-cited first
                    count = Counter(cid for ts in c_matches for t in ts for cid in t.chunk_ids)
                    capped = False
                    for m in scope:
                        ids = sorted([c for c in count if c.startswith(m + ":")], key=lambda c: (-count[c], c))
                        capped |= len(ids) > config.MAX_CYPHER_CHUNKS_PER_MEETING
                        for cid in ids[:config.MAX_CYPHER_CHUNKS_PER_MEETING]:
                            c = meetings.chunk_by_id(cid)
                            chunks_by_meeting[m].append(c)
                            chunk_seen.add(cid)
                            resp["chunks"].append(_chunk_view(c, None, "cited_by_rows"))
                    resp["chunks_capped"] = capped
        else:
            resp["stages"]["cypher"] = {"status": st, "error": err}
            resp["fallback_reason"] = "cypher_timeout" if st == "timeout" else "cypher_error"
            resp["notices"].append(f"The graph query {'timed out after %d s' % to['cypher'] if st == 'timeout' else 'failed'}; "
                                   "answered from the transcript only.")

    # transcript
    if fut_rank is not None:
        st, ranked, err = _wait(fut_rank, started + to["retrieval"])
        timing["retrieval_ms"] = int(1000 * (time.time() - started))
        if st == "ok":
            for m in scope:
                best_sim[m] = ranked.get(m, [(None, None)])[0][1] if ranked.get(m) else None
            per_m = config.ASK_TOP_K_PER_MEETING if mode == "auto" else config.TOP_K_PER_MEETING
            overall = config.ASK_TOP_K_OVERALL if mode == "auto" else 0
            picked = select_chunks({m: ranked.get(m, []) for m in scope}, deps.floor, per_m, overall)
            n = 0
            for m in scope:
                for cid, sim in picked.get(m, []):
                    if cid in chunk_seen:
                        continue
                    c = meetings.chunk_by_id(cid)
                    chunks_by_meeting[m].append(c)
                    chunk_seen.add(cid)
                    resp["chunks"].append(_chunk_view(c, sim, "retrieval"))
                    n += 1
            resp["stages"]["retrieval"] = {"status": "ok", "chunks": n}
        else:
            resp["stages"]["retrieval"] = {"status": st, "error": err}
            resp["retrieval_error"] = err or f"timed out after {to['retrieval']} s"
            resp["notices"].append(f"Transcript search {'timed out' if st == 'timeout' else 'failed'}; "
                                   "answered from the graph only.")

    # ---- 3. One cited answer, with the relevance gate
    material_text, owners, material = _render_by_meeting(scope, cited_pairs, chunks_by_meeting, mode == "cypher")
    for ref, cids in owners.items():
        allowed[ref] = sorted(set(allowed.get(ref, [])) | set(cids))
    material_meetings = sorted({r.split("#")[0] for r in allowed}, key=scope.index) if allowed else []

    lines_out: Dict[str, List[Dict]] = defaultdict(list)
    on_subject: Dict[str, bool] = {}
    notes: Dict[str, str] = {}
    gate_unverified: List[str] = []           # said on subject, but its quoted words aren't in its material
    gate_no_amount: List[str] = []            # amount question, but no cited utterance states an amount
    dropped = dropped_irrelevant = 0
    answer_status = "skipped"
    if allowed:
        dates = meetings.meeting_dates()
        user = [f"Question: {question}"]
        if q_search != question:
            user.append(f"(Names as the meetings record them: {q_search})")
        user.append("Meetings searched, in date order: " + ", ".join(f"{m} ({dates.get(m, '')})" for m in scope))
        user += ["", "MATERIAL, BY MEETING. GRAPH FACTS were extracted automatically, each from the utterance named "
                 "after the arrow. TRANSCRIPT lines are: utterance id, time, speaker: text.", "", material_text]
        ta = time.time()
        fut_answer = _POOL.submit(deps.llm, ANSWER_SYSTEM_PROMPT, "\n".join(user))
        st, raw, err = _wait(fut_answer, ta + to["answer"])
        timing["answer_ms"] = int(1000 * (time.time() - ta))
        answer_status = st
        resp["stages"]["answer"] = {"status": st, "error": err}
        parsed = _parse_answer(raw) if st == "ok" else None
        if st == "ok" and parsed is None:
            st = answer_status = "error"
            err = "the answer couldn't be read (cut off or malformed)"
            resp["stages"]["answer"] = {"status": st, "error": err}
        if st == "ok":
            try:
                resp["answer"]["asked_subject"] = json.loads(raw).get("asked_subject")
            except (json.JSONDecodeError, TypeError, AttributeError):
                pass
            notes = {str(o.get("meeting", "")).strip(): str(o.get("notes", ""))[:300] for o in parsed}
            for obj in parsed:
                m_id = str(obj.get("meeting", "")).strip()
                if _MEETING_RE.match(m_id):
                    said = bool(obj.get("on_subject"))
                    ok = (said and _evidence_in(notes.get(m_id, ""), material.get(m_id, ""))
                          and _subject_in(material.get(m_id, ""), resp["answer"].get("asked_subject") or question))
                    if said and not ok:
                        gate_unverified.append(m_id)
                    on_subject[m_id] = on_subject.get(m_id, False) or ok
            seen = set()
            for obj in parsed:
                for ln in obj.get("statements") or []:
                    if not isinstance(ln, dict):
                        continue
                    text = str(ln.get("text", "")).strip()
                    mm = _CITE_RE.search(str(ln.get("cite", "")))
                    ref = uref(mm.group(1), int(mm.group(2))) if mm else None
                    if not text or ref is None or ref not in allowed or mm.group(1) not in scope or (text, ref) in seen:
                        dropped += 1
                        continue
                    m_id = mm.group(1)
                    if not on_subject.get(m_id, False):
                        dropped_irrelevant += 1
                        continue
                    seen.add((text, ref))
                    lines_out[m_id].append({"text": text, "source": "graph" if ref in row_refs else "transcript",
                                            "citation": _citation(m_id, int(mm.group(2)), allowed[ref])})
            # Amount questions: a meeting stays only if one of its cited utterances
            # (the transcript text, never the model's wording) states an amount.
            if asks_for_amount(question):
                for m_id in list(lines_out):
                    if not any(has_amount(l["citation"]["quote"]) for l in lines_out[m_id]):
                        dropped_irrelevant += len(lines_out.pop(m_id))
                        on_subject[m_id] = False
                        gate_no_amount.append(m_id)
        else:
            resp["message"] = (f"The answer step {'timed out after %d s' % to['answer'] if st == 'timeout' else 'failed'}"
                               f"{' (' + err + ')' if st == 'error' and err else ''}. "
                               "Nothing was made up; the material found is listed on the right. Ask again.")

    # ---- 4. Every meeting in scope: answered or no match, with a reason
    per_meeting, no_match, contributed = [], [], set()
    for m in scope:
        ls = sorted(lines_out.get(m, []), key=lambda x: x["citation"]["start"])
        has_rows, has_chunks = m in rows_meetings, bool(chunks_by_meeting.get(m))
        if ls:
            srcs = {x["source"] for x in ls}
            contributed |= srcs
            m_mode = "graph+transcript" if srcs == {"graph", "transcript"} else srcs.pop()
            per_meeting.append({"meeting_id": m, "mode": m_mode, "status": "answered", "reason": None, "lines": ls,
                                "on_subject": True, "gate_notes": notes.get(m)})
            continue
        if answer_status in ("timeout", "error"):
            reason = "the answer step did not finish"
        elif not has_rows and not has_chunks:
            best = best_sim.get(m)
            reason = ("nothing in the graph, and no transcript excerpt above the similarity floor"
                      + (f" (best {best:.2f} < {deps.floor})" if best is not None else ""))
        elif m in gate_no_amount:
            reason = "the question asks for an amount, and none of its cited lines states one"
        elif on_subject.get(m) is False and m in on_subject:
            reason = "its graph facts and excerpts are about something else"
        else:
            reason = "its graph facts and excerpts did not answer the question"
        per_meeting.append({"meeting_id": m, "mode": "none", "status": "no_match", "reason": reason, "lines": [],
                            "on_subject": on_subject.get(m), "gate_notes": notes.get(m)})
        no_match.append(m)

    resp["mode"] = ("graph+transcript" if contributed == {"graph", "transcript"} else
                    contributed.pop() if contributed else "none")
    n_lines = sum(len(p["lines"]) for p in per_meeting)
    resp["answer"]["gate_unverified"] = gate_unverified
    resp["answer"]["gate_no_amount"] = gate_no_amount
    resp["answer"].update(meetings=per_meeting, no_match=no_match, lines_returned=n_lines,
                          lines_dropped_uncited=dropped, lines_dropped_irrelevant=dropped_irrelevant,
                          searched=scope, material_meetings=material_meetings)
    if n_lines == 0 and answer_status not in ("timeout", "error"):
        resp["message"] = "No answer in these meetings: " + ", ".join(scope) + "."
    timing["total_ms"] = int(1000 * (time.time() - t0))
    resp["timing"] = timing
    return resp
