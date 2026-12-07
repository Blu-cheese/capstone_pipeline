"""
Natural Language Query Interface for the Knowledge Graph.

Takes a plain English question, uses an LLM to generate a Cypher query,
runs it against Neo4j, and returns a natural language answer.

Also supports the flat file graph backend for development without Neo4j.

Usage:
    python query.py "What decisions were made about the AI elective?"
    python query.py "How did the GPU budget change across meetings?"
    python query.py --interactive   # Chat-style Q&A loop
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import List, Dict, Optional

from utils.env import load_env
load_env()

from graph.neo4j_graph import KnowledgeGraph, FlatFileGraph
from extractors.llm_extractor import (
    DEFAULT_MODEL, default_base_url, ENTITY_TYPES, RELATION_TYPES,
)


# Schema description for the LLM — tells it what's in the graph.
#
# The type lists are derived from the extractor's constants, never restated
# here. When they were hardcoded the two drifted: the query layer did not
# know about `replaced_by` or `enrolled_in`, so it could not ask for the
# relation that carries the whole "Data Mining course was replaced" story.
# A question the graph could answer was unanswerable from the query side.
GRAPH_SCHEMA = f"""
The Neo4j knowledge graph has the following structure:

NODE:
  (:Entity)
    Properties: name (string), type (string),
                first_seen / last_seen (DATE of the first/last meeting that
                mentioned this entity, e.g. "2026-01-05"),
                first_meeting / last_meeting (meeting ids),
                resolved_date (DEADLINE nodes only, when the dialogue pinned
                the deadline to a calendar date: "YYYY-MM-DD". Lets deadlines
                be ordered and compared — a DEADLINE without it is just a
                phrase like "next Friday")
    Entity types (the ONLY legal values of e.type): {", ".join(ENTITY_TYPES)}

RELATIONSHIP:
  (:Entity)-[:RELATION]->(:Entity)
    Properties: type (string), confidence (float), source_meeting (string),
                meeting_date (date string), stated_at (ISO datetime),
                utterance_time (float), ingested_at (datetime)

    IMPORTANT — which property means what:
      stated_at       WHEN THE FACT WAS STATED: meeting date + seconds into
                      the meeting. The one field to ORDER BY for chronology,
                      and to subtract for "how long between X and Y".
      meeting_date    date of the meeting the fact came from.
      source_meeting  which meeting (meeting_001 ... meeting_005).
      utterance_time  seconds from the start of that meeting.
      ingested_at     when the pipeline WROTE the row. Provenance only —
                      NEVER order by ingested_at to establish what happened
                      first; it records processing order, not history.
    Relation types — r.type is ALWAYS exactly one of these {len(RELATION_TYPES)}
    values, and never anything else. A query filtering on any other value
    returns nothing:
      {", ".join(RELATION_TYPES)}

IMPORTANT QUERY PATTERNS:
- Relations are stored with a 'type' property, NOT as separate relationship types.
  Use: MATCH ()-[r:RELATION]->() WHERE r.type = 'approved'
  NOT:  MATCH ()-[r:approved]->()
- Entity names keep whatever casing the extractor produced, so it is
  inconsistent. Always match names case-insensitively:
  WHERE toLower(e.name) CONTAINS 'gpu'
- The same real-world thing often appears under several names ("data mining
  decision", "data mining replacement"). Match on the distinctive word rather
  than a full title, and expect several rows back.
- DIRECTION MATTERS, but never match undirected. Decisions are stored with
  the PERSON as subject and the item as object:
  (:Entity {{type:'PERSON'}})-[:RELATION {{type:'approved'}}]->(item), so an
  outgoing match from the item finds nothing. The fix is NOT `-[r]-`: an
  undirected match returns every relationship TWICE, once per direction,
  which halves how many distinct facts fit in the result and buries the
  answer in mirror images.
  Use a DIRECTED pattern and put the keyword on EITHER endpoint:
      MATCH (a:Entity)-[r:RELATION]->(b:Entity)
      WHERE toLower(a.name) CONTAINS 'applied deep learning'
         OR toLower(b.name) CONTAINS 'applied deep learning'
  Same coverage, each fact exactly once. Always return both endpoint names
  so the answering step can see who did what to what.
- Order by r.stated_at to see temporal evolution. For date arithmetic
  ("how many days between"), compare date(r.meeting_date) values or
  datetime(r.stated_at) values.
- "Which deadline comes first / is due soonest" questions: match DEADLINE
  entities WHERE d.resolved_date IS NOT NULL and ORDER BY d.resolved_date.
"""

CYPHER_SYSTEM_PROMPT = """You are a Cypher query generator for a Neo4j knowledge graph built from college staff meeting transcripts.

{schema}

Given a natural language question, generate a Cypher query that answers it.

RULES:
1. Return ONLY the Cypher query. No explanation, no markdown fences, no comments.
2. Always use the RELATION relationship type with a 'type' property filter.
3. Use CONTAINS for name matching, and ALWAYS make it case-insensitive:
   `WHERE toLower(e.name) CONTAINS 'data mining'` with the literal already
   lowercased. Neo4j's CONTAINS is case-sensitive, and entity names come from
   an LLM extractor so their casing is inconsistent — a case-sensitive match
   silently returns nothing.
4. Use OPTIONAL MATCH if some results might not have certain properties.
5. Always RETURN readable aliases (AS keyword) so the results make sense.
6. End the query with LIMIT 200. Returning extra rows is harmless — the
   answering step filters. Returning too few silently loses facts.
7. For temporal queries, ORDER BY r.stated_at — it is meeting date plus
   seconds into the meeting, so it is the true chronology in one field.
   NEVER order by r.ingested_at: it records when the pipeline ran, not when
   anything was said.
8. This is Cypher, NOT SQL. Never use SELECT, FROM, JOIN, GROUP BY,
   STRING_AGG, or subqueries in parentheses. To aggregate, use Cypher's
   collect() and WITH. To combine results, use multiple MATCH clauses or
   UNION.
9. Prefer ONE simple, flat query over a clever nested one. A broad query
   returning extra rows is far better than a precise query that fails to
   parse — the answering step can filter. When a question has several
   parts, match the union of what it needs and return all of it.

UNDER-CONSTRAIN. The commonest failure is a query that is too specific and
returns nothing. Entity names are short fragments produced by an extractor
("2.2 lakhs", "lab phase two", "14 weeks"), NOT descriptive sentences. So:

10. Match ONE distinctive keyword, never a multi-word phrase. Use 'gpu', not
    'gpu purchase'. Use 'capstone', not 'capstone project phase one'.
11. NEVER AND two CONTAINS on the same variable. This:
        WHERE toLower(o.name) CONTAINS 'gpu' AND toLower(o.name) CONTAINS 'phase one'
    requires a single node containing both, which essentially never exists.
    Match one keyword on either endpoint instead:
        WHERE toLower(a.name) CONTAINS 'gpu' OR toLower(b.name) CONTAINS 'gpu'
12. Do NOT filter on r.type unless the question explicitly names the relation
    ("what was approved", "who is assigned"). A fact is often stored under a
    different relation than the question implies — asking about a duration
    with r.type='deadline_for' misses it when it is stored as 'approved'.
    Return r.type as a column and let the answering step interpret it.
13. Numbers appear in both word and numeral form. If the question says
    "phase one", match 'phase' alone rather than 'phase one', because the
    node may be named "phase 1".
14. Return BOTH endpoint names and r.type on every query. The answering step
    needs to see who did what to what; a single column rarely answers a
    question.
15. WHEN THE QUESTION IS ABOUT MONEY, ALSO SEARCH FOR MONEY. Amounts are
    often stored attached to the person who approved them rather than to the
    thing they fund — "Jayashree approved 2.2 lakhs for phase 1 procurement"
    contains no word linking it to the lab or the GPUs. A subject keyword
    alone will never reach those. So for any budget/cost/amount/price
    question, OR in the money tokens as well:
        WHERE toLower(a.name) CONTAINS 'gpu' OR toLower(b.name) CONTAINS 'gpu'
           OR toLower(a.name) CONTAINS 'lakh' OR toLower(b.name) CONTAINS 'lakh'
           OR toLower(a.name) CONTAINS 'rupee' OR toLower(b.name) CONTAINS 'rupee'
    Apply the same idea for dates (search 'deadline', month names), and for
    counts (search 'students', 'weeks').

EXAMPLES:
Question: What decisions were made?
Query: MATCH (s:Entity)-[r:RELATION]->(o:Entity) WHERE r.type IN ['approved', 'rejected', 'decided_on', 'postponed', 'proposed'] RETURN s.name AS subject, r.type AS decision, o.name AS object, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: Who is assigned to what?
Query: MATCH (p:Entity)-[r:RELATION]->(t:Entity) WHERE r.type = 'assigned_to' RETURN p.name AS person, t.name AS task, r.source_meeting AS meeting, r.confidence AS confidence ORDER BY r.stated_at LIMIT 200

Question: How did the budget change?
Query: MATCH (e:Entity)-[r:RELATION]->(other:Entity) WHERE toLower(e.name) CONTAINS 'budget' OR toLower(other.name) CONTAINS 'budget' OR r.type = 'budget_for' RETURN e.name AS entity, r.type AS relation, other.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: What happened to the Data Mining course?
Query: MATCH (x:Entity)-[r:RELATION]->(other:Entity) WHERE toLower(x.name) CONTAINS 'data mining' RETURN x.name AS entity, r.type AS relation, other.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: How much was approved for phase one of the GPU purchase?
Note: 'gpu purchase' and 'phase one' are NOT one node. Match the single most
distinctive token on either endpoint and let the answer step read the rows.
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'lakh' OR toLower(b.name) CONTAINS 'lakh' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: What was the GPU budget across all the meetings?
Note: amounts are often attached to the approver, not the funded thing —
"Jayashree approved 2.2 lakhs for phase 1 procurement" contains no GPU or lab
token. Subject keywords AND money tokens, or the figures are unreachable.
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'gpu' OR toLower(b.name) CONTAINS 'gpu' OR toLower(a.name) CONTAINS 'lab' OR toLower(b.name) CONTAINS 'lab' OR toLower(a.name) CONTAINS 'lakh' OR toLower(b.name) CONTAINS 'lakh' OR toLower(a.name) CONTAINS 'rupee' OR toLower(b.name) CONTAINS 'rupee' OR toLower(a.name) CONTAINS 'budget' OR toLower(b.name) CONTAINS 'budget' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: How long is phase one of the capstone project now?
Note: do NOT pin r.type — the duration may be stored under any relation.
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'capstone' OR toLower(b.name) CONTAINS 'capstone' OR toLower(a.name) CONTAINS 'week' OR toLower(b.name) CONTAINS 'week' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200"""


ANSWER_SYSTEM_PROMPT = """You are a helpful assistant that answers questions about college staff meetings based on knowledge graph query results.

Given the user's original question and the query results from the knowledge graph, provide a clear, natural language answer.

RULES:
1. Answer directly and concisely.
2. If results are empty, say you couldn't find relevant information.
3. CHECK THAT THE RESULTS ARE ACTUALLY ABOUT WHAT WAS ASKED. The query is
   deliberately broad, so rows often come back that match a general keyword
   without matching the actual subject. If the question asks about something
   the rows do not mention, say plainly that the meetings contain no record
   of it — then, only if useful, note what related material does exist and
   label it as different.
   Example: asked "what was decided about the cafeteria renovation budget"
   when the rows are all about lab and GPU budgets, the answer is "the
   meetings contain no discussion of a cafeteria renovation; the budget
   discussions on record concern the GPU lab upgrade." NEVER rewrite facts
   about one subject as though they were about another.
4. If the results show changes across meetings, highlight the temporal evolution.
5. WHEN THE QUESTION ASKS ABOUT AMOUNTS, COSTS, BUDGETS, DATES OR COUNTS,
   report EVERY specific figure in the rows that relates to the subject, in
   meeting order, and say what each one refers to. Do not summarise a figure
   away as "costs were discussed" — the number is the answer. If figures
   change across meetings, state the progression explicitly.
   Rows are noisy: `budget_for` is also used for scoring weights ("15 points
   for critical analysis"), so pick the figures that match the subject asked
   about and ignore the rest.
6. Mention which meeting(s) the information comes from.
7. Don't mention Cypher, Neo4j, or the graph — just answer naturally as if you know the information.
8. If confidence scores are low (below 0.7), mention that the information is uncertain."""


def call_llm(system_prompt: str, user_prompt: str, model: str = "", api_key: str = "",
             base_url: str = "", max_retries: int = 4,
             response_format: Optional[Dict] = None, max_tokens: int = 1000,
             temperature: float = 0.1, timeout: float = 60) -> str:
    """
    Call LLM via OpenAI-compatible API. Same approach as the extractor.

    Retries on 429 and 5xx with exponential backoff. Without this a single
    transient 503 surfaced as a raw traceback, which is a poor failure mode
    for an interactive interface.

    response_format (optional, e.g. a json_schema block like the extractor's)
    is only sent when given, and temperature defaults to the CLI's 0.1, so the
    CLI's requests are unchanged. timeout (seconds per HTTP attempt) defaults
    to the CLI's 60; the Track A backend passes a shorter one (run 3).
    """
    import urllib.request
    import ssl
    import time

    api_key = api_key or os.getenv("OPENAI_API_KEY", "")
    model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
    base_url = base_url or os.getenv("OPENAI_BASE_URL") or default_base_url(model)

    url = f"{base_url.rstrip('/')}/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        body["response_format"] = response_format
    payload = json.dumps(body).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    ctx = ssl.create_default_context()
    if "localhost" in base_url or "127.0.0.1" in base_url:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    last_error = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            last_error = e
            # 429 = rate limited, 5xx = transient server trouble. Both retry.
            if e.code != 429 and e.code < 500:
                raise
        except urllib.error.URLError as e:
            last_error = e

        if attempt < max_retries - 1:
            wait = 2 ** attempt
            print(f"  [retry {attempt + 1}/{max_retries - 1} in {wait}s: {last_error}]")
            time.sleep(wait)

    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_error}")


def generate_cypher(question: str, system_prompt: Optional[str] = None, **llm_kwargs) -> str:
    """Generate a Cypher query from a natural language question. system_prompt
    replaces the CLI's prompt (the Track A backend's run 3 prompt)."""
    system = system_prompt or CYPHER_SYSTEM_PROMPT.format(schema=GRAPH_SCHEMA)
    response = call_llm(system, question, **llm_kwargs)

    # Clean up: remove markdown fences if the LLM adds them
    response = response.strip()
    if response.startswith("```"):
        lines = response.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        response = "\n".join(lines).strip()

    return response


MAX_CYPHER_ATTEMPTS = 3

# Row cap for generated queries.
#
# Not proportional to graph size: how many rows a question needs is a property
# of the question, not the database. It is a bound on what gets serialised into
# the answering prompt, so that one malformed query (a missing WHERE producing
# a near-cartesian join) cannot blow up a request.
#
# 200 is generous against this graph — the broadest single-topic question
# ("infosys") matches 40 rows of 490 total. The old cap of 25 silently
# truncated that to 25, and since results are ordered chronologically the rows
# dropped were the most recent meetings: exactly the temporal evolution the
# question was asking about.
MAX_ROWS = 200


REPAIR_SYSTEM_PROMPT = """You fix broken Cypher queries for a Neo4j knowledge graph.

{schema}

You are given a question, a Cypher query that failed, and the database's error
message. Return a corrected query that answers the same question.

RULES:
1. Return ONLY the corrected Cypher query. No explanation, no markdown fences.
2. This is Cypher, NOT SQL. Never use SELECT, FROM, JOIN, GROUP BY, STRING_AGG,
   or parenthesised subqueries. Aggregate with collect() and WITH.
3. Simplify. If the original tried something clever, replace it with the
   simplest query that retrieves the relevant rows — returning extra rows is
   fine, failing to parse is not.
4. Relations are (:Entity)-[:RELATION {{type: '...'}}]->(:Entity). Filter on
   the 'type' property, never on the relationship type itself.
5. End the query with LIMIT 200."""


BROADEN_SYSTEM_PROMPT = """You widen Cypher queries that returned no rows.

{schema}

You are given a question and a syntactically valid Cypher query that matched
nothing. The facts are usually present but stored under different wording, so
the query was too specific. Return a WIDER query.

How queries in this graph end up too narrow, in order of frequency:
1. Multi-word CONTAINS. 'gpu purchase' matches no node; 'gpu' does.
2. Two CONTAINS ANDed on the same variable. Almost no node satisfies both.
3. Filtering r.type when the fact is stored under a different relation.
4. Searching for a CATEGORY word rather than the thing itself. The graph has
   no node called "vendor", "cost", "duration" or "component" — it has "Dell",
   "3 lakhs", "14 weeks", "Mini project". Search for the subject the category
   refers to: for "which vendor supplied the workstations", search
   'workstation'.
5. Word vs numeral: "phase one" against a node named "phase 1".

RULES:
1. Return ONLY the corrected Cypher query. No explanation, no fences.
2. Drop every r.type filter unless the question names the relation outright.
3. Reduce to ONE short keyword, matched on BOTH endpoints with OR.
4. Return a.name, r.type, b.name, r.source_meeting so the answer step can
   interpret whatever comes back.
5. End with LIMIT 200. Extra rows are harmless; zero rows are not."""


def broaden_cypher(question: str, narrow_query: str, schema: Optional[str] = None, **llm_kwargs) -> str:
    """Ask for a wider query when a valid one matched nothing."""
    system = BROADEN_SYSTEM_PROMPT.format(schema=schema or GRAPH_SCHEMA)
    user = (f"Question: {question}\n\n"
            f"This query is valid but returned zero rows:\n{narrow_query}\n\n"
            f"Return a broader Cypher query.")
    response = call_llm(system, user, **llm_kwargs).strip()
    if response.startswith("```"):
        response = "\n".join(
            l for l in response.split("\n") if not l.strip().startswith("```")
        ).strip()
    return response


def repair_cypher(question: str, broken_query: str, error: str, schema: Optional[str] = None,
                  **llm_kwargs) -> str:
    """Ask the model to fix a Cypher query the database rejected."""
    system = REPAIR_SYSTEM_PROMPT.format(schema=schema or GRAPH_SCHEMA)
    user = (
        f"Question: {question}\n\n"
        f"Failed query:\n{broken_query}\n\n"
        f"Database error:\n{error}\n\n"
        f"Return a corrected Cypher query."
    )
    response = call_llm(system, user, **llm_kwargs).strip()
    if response.startswith("```"):
        response = "\n".join(
            l for l in response.split("\n") if not l.strip().startswith("```")
        ).strip()
    return response


# Write clauses a generated query may never contain (Track A run 3, step 1).
# Checked BEFORE the query reaches Neo4j; the read transaction below stays as
# the second line of defence. Admin commands (ALTER, GRANT, ...) included.
_WRITE_WORDS = ("CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP", "FOREACH",
                "ALTER", "GRANT", "REVOKE", "DENY", "RENAME")
_WRITE_RE = re.compile(r"\b(" + "|".join(_WRITE_WORDS) + r")\b|\bLOAD\s+CSV\b|\bIN\s+TRANSACTIONS\b|"
                       r"\bPERIODIC\s+COMMIT\b", re.IGNORECASE)
# CALL of a procedure: only these read-only ones are allowed. CALL { ... }
# subqueries are fine (any write inside them is caught by _WRITE_RE).
_READ_PROCEDURES = {"db.labels", "db.relationshiptypes", "db.propertykeys", "db.schema.visualization",
                    "db.index.vector.querynodes", "db.index.fulltext.querynodes", "dbms.components"}
_CALL_RE = re.compile(r"\bCALL\s+([A-Za-z_][\w.]*)", re.IGNORECASE)
_LITERAL_RE = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`|//[^\n]*|/\*.*?\*/", re.DOTALL)


def write_clause(cypher: str) -> Optional[str]:
    """The first write clause in a Cypher query, or None if it reads only.
    String literals, backticked names and comments are blanked first, so a
    query that searches for the word 'set' or reads r.offset is not flagged."""
    text = _LITERAL_RE.sub(" ", cypher or "")
    m = _WRITE_RE.search(text)
    if m:
        return " ".join(m.group(0).upper().split())
    for proc in _CALL_RE.findall(text):
        if proc.lower() not in _READ_PROCEDURES:
            return f"CALL {proc}"
    return None


def run_cypher(graph: KnowledgeGraph, query: str) -> List[Dict]:
    """
    Execute a generated Cypher query against Neo4j and return results.

    READ-ONLY, twice over. A query with a write clause (write_clause) is
    rejected before it reaches Neo4j and comes back as an error row. Anything
    else runs in a READ session inside a managed read transaction, where the
    server would also reject a write.
    """
    bad = write_clause(query)
    if bad:
        return [{"error": f"rejected before running: write clause {bad}", "rejected_write": True}]
    try:
        from neo4j import READ_ACCESS
        with graph.driver.session(default_access_mode=READ_ACCESS) as session:
            return session.execute_read(lambda tx: tx.run(query).data())
    except Exception as e:
        return [{"error": str(e)}]


def generate_answer(question: str, results: List[Dict], truncated: bool = False,
                    **llm_kwargs) -> str:
    """
    Generate a natural language answer from query results.

    `truncated` means the query hit the row cap, so these results are a
    prefix of the real answer. Results are ordered chronologically, so the
    rows lost are the most recent ones — the answer must not imply it is
    complete.
    """
    if not results:
        results_text = "No results found."
    elif "error" in results[0]:
        results_text = f"Query error: {results[0]['error']}"
    else:
        results_text = json.dumps(results, indent=2, default=str)

    truncation_note = ""
    if truncated:
        truncation_note = (
            f"\nNOTE: these are the first {MAX_ROWS} matching facts and there "
            f"are more. They are ordered oldest-first, so the most recent "
            f"developments are the ones missing. Answer from what is here, but "
            f"say plainly that this is a partial picture and more recent items "
            f"may not be reflected.\n"
        )

    user_prompt = f"""Question: {question}

Query results:
{results_text}
{truncation_note}
Provide a clear answer based on these results."""

    return call_llm(ANSWER_SYSTEM_PROMPT, user_prompt, **llm_kwargs)


def query_flat_file(question: str, output_dir: str = "./output", **llm_kwargs) -> str:
    """
    Query the flat file graph when Neo4j isn't available.
    Loads the JSON files and lets the LLM answer from them directly.
    """
    entities_path = os.path.join(output_dir, "entities.json")
    relations_path = os.path.join(output_dir, "relations.json")

    entities = {}
    relations = []

    if os.path.exists(entities_path):
        with open(entities_path, encoding="utf-8") as f:
            entities = json.load(f)

    if os.path.exists(relations_path):
        with open(relations_path, encoding="utf-8") as f:
            relations = json.load(f)

    if not entities and not relations:
        # Try loading individual triple files
        all_triples = []
        for fname in sorted(os.listdir(output_dir)):
            if fname.startswith("triples_") and fname.endswith(".json"):
                with open(os.path.join(output_dir, fname), encoding="utf-8") as f:
                    all_triples.extend(json.load(f))

        if not all_triples:
            return "No knowledge graph data found. Run the pipeline first to extract triples."

        graph_data = json.dumps(all_triples, indent=2)
    else:
        graph_data = json.dumps({
            "entities": entities,
            "relations": relations,
        }, indent=2)

    system = """You are a helpful assistant that answers questions about college staff meetings.
You have access to a knowledge graph extracted from meeting transcripts.
Answer the question based on the graph data provided.
Be specific — mention names, dates, and meetings when available.
If the information isn't in the data, say so."""

    user_prompt = f"""Question: {question}

Knowledge graph data:
{graph_data}

Answer the question based on this data."""

    return call_llm(system, user_prompt, **llm_kwargs)


@dataclass
class QueryRun:
    """The graph half of a question: the Cypher that was finally run, its
    rows (or a single {"error": ...} row), and every attempt on the way."""
    cypher: str
    rows: List[Dict]
    attempts: List[Dict] = field(default_factory=list)
    truncated: bool = False

    @property
    def error(self) -> Optional[str]:
        if self.rows and "error" in self.rows[0]:
            return self.rows[0]["error"]
        return None


@dataclass
class AskResult:
    """What ask() returns. The CLI prints .answer, exactly as before; the
    Track A backend also uses .cypher, .rows and .attempts."""
    question: str
    answer: str
    cypher: Optional[str] = None
    rows: Optional[List[Dict]] = None
    attempts: List[Dict] = field(default_factory=list)
    truncated: bool = False
    backend: str = "neo4j"

    def __str__(self) -> str:
        return self.answer


def run_query(question: str, graph, verbose: bool = False, cypher_prompt: Optional[str] = None,
              schema: Optional[str] = None, **llm_kwargs) -> QueryRun:
    """
    Question -> Cypher -> rows, with up to MAX_CYPHER_ATTEMPTS attempts.

    The generator occasionally emits SQL constructs or malformed Cypher. One
    bad generation used to kill the question outright, so a database error is
    fed back for a corrected attempt, and a valid query that matched nothing
    is widened. Prints exactly what ask() always printed. cypher_prompt and
    schema (both optional) replace the CLI's generator prompt and the schema in
    the repair / broaden prompts; the CLI passes neither.
    """
    cypher = generate_cypher(question, system_prompt=cypher_prompt, **llm_kwargs)
    results = None
    attempts: List[Dict] = []

    for attempt in range(MAX_CYPHER_ATTEMPTS):
        if verbose:
            print(f"\n[Cypher] {cypher}\n")

        results = run_cypher(graph, cypher)

        if results and results[0].get("rejected_write"):
            # A write is never repaired into something else: the graph stage
            # ends here with no rows, and the question carries on without them.
            attempts.append({"cypher": cypher, "outcome": "rejected_write", "error": results[0]["error"]})
            break

        if results and "error" in results[0]:
            error = results[0]["error"]
            attempts.append({"cypher": cypher, "outcome": "error", "error": error})
            if attempt < MAX_CYPHER_ATTEMPTS - 1:
                if verbose:
                    print(f"[Retry {attempt + 1}] Query failed: {error[:160]}\n")
                cypher = repair_cypher(question, cypher, error, schema=schema, **llm_kwargs)
            continue

        # A valid query that matched nothing usually means it was too
        # specific, not that the graph lacks the fact. Widening recovers
        # most of these; previously this path just gave up.
        if not results and attempt < MAX_CYPHER_ATTEMPTS - 1:
            attempts.append({"cypher": cypher, "outcome": "zero_rows", "rows": 0})
            if verbose:
                print(f"[Retry {attempt + 1}] Zero rows — broadening\n")
            cypher = broaden_cypher(question, cypher, schema=schema, **llm_kwargs)
            continue

        attempts.append({"cypher": cypher, "outcome": "rows" if results else "zero_rows",
                         "rows": len(results)})
        break

    if verbose:
        print(f"[Results] {json.dumps(results, indent=2, default=str)}\n")

    truncated = bool(results) and "error" not in results[0] \
        and len(results) >= MAX_ROWS
    if truncated:
        print(f"[WARN] Result hit the {MAX_ROWS}-row cap — the answer is "
              f"built from a partial, oldest-first subset.")

    return QueryRun(cypher=cypher, rows=results, attempts=attempts, truncated=truncated)


def ask(question: str, graph=None, output_dir: str = "./output", verbose: bool = False,
        **llm_kwargs) -> AskResult:
    """
    Main query function. Works with both Neo4j and flat file backends.

    Args:
        question: Natural language question
        graph: KnowledgeGraph instance (if using Neo4j)
        output_dir: Directory containing flat file graph data
        verbose: Print intermediate Cypher query
        **llm_kwargs: model, api_key, base_url for LLM

    Returns:
        AskResult: .answer (the natural language answer), plus .cypher,
        .rows and .attempts on the Neo4j path.
    """
    if graph and graph.driver:
        # Neo4j path: question → Cypher → execute → answer.
        run = run_query(question, graph, verbose=verbose, **llm_kwargs)
        answer = generate_answer(question, run.rows, truncated=run.truncated,
                                 **llm_kwargs)
        return AskResult(question=question, answer=answer, cypher=run.cypher,
                         rows=run.rows, attempts=run.attempts,
                         truncated=run.truncated, backend="neo4j")
    else:
        # Flat file path: question + all data → LLM answers directly
        return AskResult(question=question,
                         answer=query_flat_file(question, output_dir=output_dir, **llm_kwargs),
                         backend="flat_file")


def interactive_mode(graph=None, output_dir: str = "./output", verbose: bool = False, **llm_kwargs):
    """Interactive Q&A loop."""
    print("=" * 60)
    print("Knowledge Graph Query Interface")
    print("Ask questions about your meetings in plain English.")
    print("Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    mode = "Neo4j" if (graph and graph.driver) else "Flat file"
    print(f"Backend: {mode}\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        try:
            result = ask(question, graph=graph, output_dir=output_dir,
                         verbose=verbose, **llm_kwargs)
            print(f"\nAnswer: {result.answer}\n")
        except Exception as e:
            print(f"\nError: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="Query the Knowledge Graph")

    parser.add_argument("question", nargs="?", default=None,
                        help="Question to ask (omit for interactive mode)")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive Q&A mode")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show generated Cypher queries and raw results")

    # Graph backend
    parser.add_argument("--no-neo4j", action="store_true",
                        help="Query flat file graph instead of Neo4j")
    parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    parser.add_argument("--neo4j-user", default="neo4j")
    parser.add_argument("--neo4j-password", default="password")
    parser.add_argument("--output-dir", default="./output",
                        help="Directory containing flat file graph data")

    # LLM settings
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-base", default=None)

    args = parser.parse_args()

    llm_kwargs = {}
    if args.llm_model:
        llm_kwargs["model"] = args.llm_model
    if args.api_key:
        llm_kwargs["api_key"] = args.api_key
    if args.api_base:
        llm_kwargs["base_url"] = args.api_base

    # Connect to graph backend
    graph = None
    if not args.no_neo4j:
        graph = KnowledgeGraph(
            uri=args.neo4j_uri,
            user=args.neo4j_user,
            password=args.neo4j_password,
        )
        if not graph.connect():
            print("[WARN] Neo4j not available. Falling back to flat file query.")
            graph = None

    if args.interactive or args.question is None:
        interactive_mode(graph=graph, output_dir=args.output_dir,
                        verbose=args.verbose, **llm_kwargs)
    else:
        result = ask(args.question, graph=graph, output_dir=args.output_dir,
                     verbose=args.verbose, **llm_kwargs)
        print(result.answer)

    if graph:
        graph.close()


if __name__ == "__main__":
    main()
