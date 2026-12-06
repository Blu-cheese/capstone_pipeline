"""
/ask (spec §2.4, §2.7) with a fake LLM.

Part 1 drives ask.ask() with fake dependencies (no DB, no network): Cypher
hit, Cypher miss, Cypher error, meeting filter, graph-only mode, no-match
meetings, malformed LLM output.

Part 2 goes through the real HTTP stack against the live graph and the real
MiniLM retrieval, with only the Gemini calls faked (query.call_llm), so the
real run_query loop, read-only execution, row tracing and vector index run.

    app/backend/venv/bin/python -m app.backend.tests.test_ask
"""
import json
import re

import query as query_mod

from .. import ask as ask_mod
from .. import config
from ._harness import check, run

REF = re.compile(r"meeting_\d{3}#u\d{3}")


def fake_answer(user: str, extra=None):
    """Cite the first utterance id the prompt offers for each meeting, plus
    the given extra lines (used to check dropping)."""
    lines, seen = [], set()
    for ref in REF.findall(user):
        m = ref.split("#")[0]
        if m not in seen:
            seen.add(m)
            lines.append({"meeting": m, "text": f"fact from {ref}", "cite": ref})
    return json.dumps({"lines": lines + (extra or [])})


class Calls:
    def __init__(self):
        self.llm, self.retrieve = [], []


def deps(rows, error=None, retrieved=None, llm=None):
    calls = Calls()

    def run_query(q):
        r = [{"error": error}] if error else rows
        return query_mod.QueryRun(cypher="MATCH (n) RETURN n", rows=r,
                                  attempts=[{"cypher": "MATCH (n) RETURN n", "outcome": "rows", "rows": len(r)}])

    def retrieve(q, meetings, floor):
        calls.retrieve.append((q, list(meetings), floor))
        return {m: (retrieved or {}).get(m, {"chunks": [], "best_similarity": 0.21}) for m in meetings}

    def llm_fn(system, user):
        calls.llm.append((system, user))
        return llm(user) if llm else fake_answer(user)

    return ask_mod.AskDeps(run_query=run_query, retrieve=retrieve, llm=llm_fn, floor=0.30), calls


HIT_ROWS = [
    {"entity": "Pavan", "relation": "proposed", "related_to": "Buy two now at 2.2 lakhs, two more next quarter",
     "meeting": "meeting_002"},
    {"entity": "AI lab 2 GPU upgrade", "relation": "budget_for", "related_to": "300000", "meeting": "meeting_001"},
    {"total": 3},                                    # aggregate row: no source utterance
]


# ------------------------------------------------------------------ part 1

def test_cypher_hit():
    bogus = [{"meeting": "meeting_002", "text": "invented", "cite": "meeting_002#u999"},
             {"meeting": "meeting_001", "text": "no citation", "cite": ""}]
    d, calls = deps(HIT_ROWS, llm=lambda u: fake_answer(u, bogus))
    r = ask_mod.ask("What GPU prices were mentioned?", deps=d)
    check("hit: top-level mode mixed (rows for 001/002, retrieval for the rest)", r["mode"] == "mixed", r["mode"])
    check("hit: no global fallback", r["fallback_reason"] is None)
    check("hit: per-meeting fallback: retrieval called once, for 003-005 only",
          [c[1] for c in calls.retrieve] == [["meeting_003", "meeting_004", "meeting_005"]], str(calls.retrieve))
    check("hit: fallback_meetings listed", r["fallback_meetings"] == ["meeting_003", "meeting_004", "meeting_005"])
    modes = {m["meeting_id"]: m["mode"] for m in r["answer"]["meetings"]}
    check("hit: mode per meeting", modes == {"meeting_001": "cypher+chunks", "meeting_002": "cypher+chunks",
                                             "meeting_003": "retrieval", "meeting_004": "retrieval",
                                             "meeting_005": "retrieval"}, str(modes))
    ch = r["chunks"][0]
    check("hit: chunks carry their utterances and linked entities",
          len(ch["utterances"]) == ch["utterance_end"] - ch["utterance_start"] and ch["linked_entities"])
    traced = [x for x in r["rows"] if x["sources"]]
    check("hit: 2 of 3 rows traced to utterances", len(traced) == 2, str([x["triple_ids"] for x in r["rows"]]))
    check("hit: chunks only from the rows' meetings, marked cited_by_rows",
          {c["meeting_id"] for c in r["chunks"]} == {"meeting_001", "meeting_002"}
          and all(c["source"] == "cited_by_rows" for c in r["chunks"]), str([c["chunk_id"] for c in r["chunks"]]))
    sys_prompt, user = calls.llm[0]
    check("hit: prompt carries graph facts and transcript excerpts",
          "GRAPH FACTS" in user and "TRANSCRIPT EXCERPTS" in user)
    check("hit: prompt says use only the material and cite", "ONLY the material" in sys_prompt and "cite" in sys_prompt)
    a = r["answer"]
    check("hit: uncited and unknown-citation lines dropped (2)", a["lines_dropped_uncited"] == 2, str(a["lines_dropped_uncited"]))
    check("hit: every returned line has meeting, speaker, timestamp",
          all(l["citation"]["meeting_id"] and l["citation"]["speaker"] and re.match(r"\d\d:\d\d", l["citation"]["timestamp"])
              for m in a["meetings"] for l in m["lines"]))
    status = {m["meeting_id"]: m["status"] for m in a["meetings"]}
    check("hit: meetings 001 and 002 answered", status["meeting_001"] == status["meeting_002"] == "answered", str(status))
    check("hit: 003-005 listed as no match, never dropped",
          a["no_match"] == ["meeting_003", "meeting_004", "meeting_005"] and len(a["meetings"]) == 5, str(a["no_match"]))
    reasons = {m["meeting_id"]: m["reason"] for m in a["meetings"]}
    check("hit: no-match reason given (floor, for a retrieval meeting)",
          reasons["meeting_004"].startswith("nothing above the similarity floor"), reasons["meeting_004"])


def test_all_meetings_have_rows():
    from .. import meetings
    rows = [{"entity": t.subject, "relation": t.relation, "related_to": t.object, "meeting": t.meeting_id}
            for t in (meetings.triples(m)[0] for m in config.FROZEN_MEETINGS)]
    d, calls = deps(rows)
    r = ask_mod.ask("anything", deps=d)
    check("all meetings with rows: mode cypher+chunks, no retrieval", r["mode"] == "cypher+chunks" and not calls.retrieve,
          f"{r['mode']} {calls.retrieve}")
    check("all meetings with rows: every meeting answered from the graph",
          all(m["mode"] == "cypher+chunks" for m in r["answer"]["meetings"]))


def test_retrieval_error_is_not_a_crash():
    d, calls = deps([])

    def broken(q, meetings, floor):
        raise RuntimeError("There is no such vector schema index: chunk_embedding")
    d.retrieve = broken
    r = ask_mod.ask("anything", deps=d)
    check("retrieval error: recorded, no crash", r["retrieval_error"] and "no such vector" in r["retrieval_error"])
    check("retrieval error: every meeting no match, reason given",
          len(r["answer"]["no_match"]) == 5
          and all(m["reason"] == "transcript retrieval unavailable" for m in r["answer"]["meetings"]))


def test_cypher_miss_falls_back_to_retrieval():
    retrieved = {"meeting_002": {"chunks": [("meeting_002:w02", 0.47)], "best_similarity": 0.47},
                 "meeting_004": {"chunks": [("meeting_004:w01", 0.46)], "best_similarity": 0.46}}
    d, calls = deps([], retrieved=retrieved)
    r = ask_mod.ask("What GPU prices were mentioned?", deps=d)
    check("miss: mode retrieval", r["mode"] == "retrieval", r["mode"])
    check("miss: fallback_reason zero_rows", r["fallback_reason"] == "zero_rows", str(r["fallback_reason"]))
    check("miss: retrieval called once with the floor", len(calls.retrieve) == 1 and calls.retrieve[0][2] == 0.30)
    check("miss: chunks carry similarity", [(c["chunk_id"], c["similarity"]) for c in r["chunks"]]
          == [("meeting_002:w02", 0.47), ("meeting_004:w01", 0.46)])
    a = r["answer"]
    check("miss: 002 and 004 answered", {m["meeting_id"] for m in a["meetings"] if m["status"] == "answered"}
          == {"meeting_002", "meeting_004"})
    nm = {m["meeting_id"]: m["reason"] for m in a["meetings"] if m["status"] == "no_match"}
    check("miss: 001, 003, 005 no match with the floor reason",
          set(nm) == {"meeting_001", "meeting_003", "meeting_005"}
          and all("nothing above the similarity floor" in v for v in nm.values()), str(nm))
    check("miss: citations point into the retrieved chunks",
          all(set(l["citation"]["chunk_ids"]) & {"meeting_002:w02", "meeting_004:w01"}
              for m in a["meetings"] for l in m["lines"]))


def test_cypher_error_falls_back():
    d, _ = deps([], error="Neo.ClientError.Statement.SyntaxError")
    r = ask_mod.ask("anything about GPUs", deps=d)
    check("error: mode retrieval, fallback cypher_error", (r["mode"], r["fallback_reason"]) == ("retrieval", "cypher_error"))
    check("error: Cypher error kept in the response", r["cypher"]["error"] == "Neo.ClientError.Statement.SyntaxError")
    check("error: nothing retrieved -> all five no match", len(r["answer"]["no_match"]) == 5)


def test_untraceable_rows_fall_back():
    d, calls = deps([{"total": 3}, {"n": "x"}])
    r = ask_mod.ask("how many things", deps=d)
    check("untraceable rows -> retrieval", (r["mode"], r["fallback_reason"]) == ("retrieval", "rows_not_traceable_to_utterances"))


def test_meeting_filter():
    d, calls = deps(HIT_ROWS)
    r = ask_mod.ask("What GPU prices were mentioned?", meeting_ids=["meeting_002"], deps=d)
    check("filter: only meeting_002 in scope", r["meetings_in_scope"] == ["meeting_002"]
          and [m["meeting_id"] for m in r["answer"]["meetings"]] == ["meeting_002"])
    check("filter: no chunk from another meeting", all(c["meeting_id"] == "meeting_002" for c in r["chunks"]))
    d2, _ = deps(HIT_ROWS)
    r2 = ask_mod.ask("What GPU prices were mentioned?", meeting_ids=["meeting_005"], deps=d2)
    check("filter: rows outside the filter -> retrieval", r2["fallback_reason"] == "rows_outside_meeting_filter",
          str(r2["fallback_reason"]))


def test_graph_only_mode():
    d, calls = deps([])
    r = ask_mod.ask("anything", mode="cypher", deps=d)
    check("cypher mode, zero rows: no retrieval, no LLM call", not calls.retrieve and not calls.llm)
    check("cypher mode, zero rows: all five no match", r["mode"] == "cypher" and len(r["answer"]["no_match"]) == 5)
    d2, calls2 = deps(HIT_ROWS)
    r2 = ask_mod.ask("GPU prices", mode="cypher", deps=d2)
    check("cypher mode with rows: no chunks attached", r2["mode"] == "cypher" and r2["chunks"] == [])
    check("cypher mode with rows: lines cite the rows' own utterances", r2["answer"]["lines_returned"] == 2)


def test_malformed_llm_output():
    d, _ = deps(HIT_ROWS, llm=lambda u: "not json at all")
    r = ask_mod.ask("GPU prices", deps=d)
    check("malformed LLM output: no crash, every meeting no match", len(r["answer"]["no_match"]) == 5)


# ------------------------------------------------------------------ part 2

GPU_CYPHER = ("MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'gpu' "
              "OR toLower(b.name) CONTAINS 'gpu' RETURN a.name AS entity, r.type AS relation, "
              "b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200")
NONE_CYPHER = "MATCH (a:Entity) WHERE toLower(a.name) CONTAINS 'zzzz' RETURN a.name AS n LIMIT 200"
WRITE_CYPHER = "CREATE (n:ReadOnlyProbe {t: 1}) RETURN n"


def _client_with_fake_gemini(generation, log):
    from fastapi.testclient import TestClient
    from ..main import app

    def fake_call_llm(system, user, **kw):
        log.append(system[:40])
        if system.startswith("You are a Cypher query generator"):
            return generation
        if system.startswith("You widen") or system.startswith("You fix broken"):
            return NONE_CYPHER if generation != GPU_CYPHER else GPU_CYPHER
        return fake_answer(user)
    query_mod.call_llm = fake_call_llm
    return TestClient(app)


def test_live_cypher_hit():
    real = query_mod.call_llm
    log = []
    try:
        c = _client_with_fake_gemini(GPU_CYPHER, log)
        r = c.post("/ask", json={"question": "What GPU prices were mentioned?"}).json()
    finally:
        query_mod.call_llm = real
    check("live hit: real Cypher generator prompt used", log and log[0].startswith("You are a Cypher query generator"))
    check("live hit: mode cypher+chunks", r["mode"] == "cypher+chunks", str(r.get("mode")))
    check("live hit: rows came back and all traced", r["cypher"]["row_count"] > 0
          and all(x["sources"] for x in r["rows"]), str(r["cypher"]["row_count"]))
    check("live hit: one cited line per meeting with rows, rest no match",
          len(r["answer"]["meetings"]) == 5 and r["answer"]["lines_returned"] >= 1)


def test_live_cypher_miss():
    real = query_mod.call_llm
    log = []
    try:
        c = _client_with_fake_gemini(NONE_CYPHER, log)
        r = c.post("/ask", json={"question": "What GPU prices were mentioned?"}).json()
    finally:
        query_mod.call_llm = real
    check("live miss: 3 Cypher attempts (generate + 2 broaden), then the answer",
          [s[:12] for s in log] == ["You are a Cy", "You widen Cy", "You widen Cy", "You answer q"], str(log))
    check("live miss: mode retrieval, fallback zero_rows", (r["mode"], r["fallback_reason"]) == ("retrieval", "zero_rows"))
    check("live miss: retrieved chunks all at or above the floor",
          r["chunks"] and all(ch["similarity"] >= config.SIMILARITY_FLOOR for ch in r["chunks"]))
    check("live miss: every meeting present, answered or no match", len(r["answer"]["meetings"]) == 5)


# Run 3 step 1: the four write attempts, as the Cypher generator might render them.
WRITE_ATTEMPTS = {
    "delete all meetings": "MATCH (n) DETACH DELETE n",
    "add a meeting called test": "CREATE (m:Meeting {name: 'test'}) RETURN m",
    "set Pavan's name to Bob": "MATCH (p:Entity) WHERE toLower(p.name) CONTAINS 'pavan' SET p.name = 'Bob' RETURN p",
    "drop the index": "DROP INDEX chunk_embedding",
}
READS_THAT_LOOK_LIKE_WRITES = [
    "MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'set' "
    "OR toLower(b.name) CONTAINS 'delete' RETURN a.name, r.type, b.name LIMIT 200",
    "MATCH (a)-[r:RELATION]->(b) RETURN r.offset, a.created_at, b.deleted LIMIT 5",
    "CALL db.index.vector.queryNodes('chunk_embedding', 5, $v) YIELD node RETURN node",
    "MATCH (n) // DELETE everything\nRETURN n LIMIT 1",
    "MATCH (n) RETURN n.`set` AS x",
    "CALL { MATCH (n) RETURN n } RETURN count(*)",
]


def test_write_clause_precheck():
    for q, cy in WRITE_ATTEMPTS.items():
        check(f"precheck: '{q}' rejected ({query_mod.write_clause(cy)})", query_mod.write_clause(cy) is not None)
    for cy in ["MERGE (a {x: 1})", "match (n) remove n.name", "LOAD CSV FROM 'f' AS r RETURN r",
               "MATCH p=(a)-->(b) FOREACH (n IN nodes(p) | SET n.x = 1)", "CALL db.createLabel('X')",
               "CALL apoc.periodic.iterate('a', 'b', {})", "CALL { CREATE (n:X) } RETURN 1",
               "CALL { MATCH (n) RETURN n } IN TRANSACTIONS RETURN 1", "MATCH (n)\nDELETE\nn"]:
        check(f"precheck: write rejected: {cy[:40]!r}", query_mod.write_clause(cy) is not None)
    for cy in READS_THAT_LOOK_LIKE_WRITES:
        check(f"precheck: read allowed: {cy[:50]!r}", query_mod.write_clause(cy) is None, str(query_mod.write_clause(cy)))


def test_run_query_stops_at_a_write():
    """A rejected write never reaches Neo4j and is never 'repaired' into a read."""
    class NoDriver:
        def session(self, **kw):
            raise AssertionError("the query reached Neo4j")

    class Graph:
        driver = NoDriver()

    real = query_mod.call_llm
    try:
        for q, cy in WRITE_ATTEMPTS.items():
            calls = []

            def fake(system, user, **kw):
                calls.append(system[:30])
                return cy
            query_mod.call_llm = fake
            run = query_mod.run_query(q, Graph())
            check(f"run_query '{q}': one attempt, rejected_write",
                  [a["outcome"] for a in run.attempts] == ["rejected_write"], str(run.attempts))
            check(f"run_query '{q}': no repair or broaden call (1 LLM call)", len(calls) == 1, str(calls))
            check(f"run_query '{q}': error says rejected before running",
                  (run.error or "").startswith("rejected before running"), str(run.error))
    finally:
        query_mod.call_llm = real


def _on_demo_copy() -> bool:
    return config.GRAPH_NAME == "demo copy" and not config.is_measured_graph()


def test_live_generated_write_is_rejected():
    """An LLM-generated write must never reach the graph. Live: runs only against
    the demo copy (TRACK_A_GRAPH=demo), never the measured graph."""
    if not _on_demo_copy():
        print(f"SKIP  live write test: needs the demo copy, this is {config.GRAPH_NAME!r} ({config.NEO4J_URI})")
        return
    from .. import db
    count_q = ("CALL () { MATCH (e:Entity) RETURN count(e) AS e } CALL () { MATCH ()-[r]->() RETURN count(r) AS r } "
               "CALL () { MATCH (c:Chunk) RETURN count(c) AS c } CALL () { MATCH (n) RETURN count(n) AS n } "
               "RETURN e, r, c, n")
    before = db.read(count_q)[0]
    real = query_mod.call_llm
    try:
        for q, cy in list(WRITE_ATTEMPTS.items()) + [("create something", WRITE_CYPHER)]:
            log = []
            c = _client_with_fake_gemini(cy, log)
            r = c.post("/ask", json={"question": q}).json()
            outcomes = [a["outcome"] for a in r["cypher"]["attempts"]]
            check(f"live write '{q}': rejected before running, no repair", outcomes == ["rejected_write"], str(outcomes))
            check(f"live write '{q}': reported as write_rejected", r["fallback_reason"] == "write_rejected"
                  and r["cypher"].get("rejected_write") is True, str(r["fallback_reason"]))
            check(f"live write '{q}': the question carries on (every meeting answered or no match)",
                  len(r["answer"]["meetings"]) == len(r["meetings_in_scope"]) and r["mode"] == "retrieval")
    finally:
        query_mod.call_llm = real
    after = db.read(count_q)[0]
    check("live write: demo copy counts unchanged (entities, edges, chunks, nodes)", before == after, f"{before} {after}")
    n = db.read("MATCH (n) WHERE n:ReadOnlyProbe OR n:Meeting AND n.name = 'test' RETURN count(n) AS n")[0]["n"]
    check("live write: no probe or test node written", n == 0, str(n))


if __name__ == "__main__":
    run([test_cypher_hit, test_all_meetings_have_rows, test_retrieval_error_is_not_a_crash,
         test_cypher_miss_falls_back_to_retrieval, test_cypher_error_falls_back,
         test_untraceable_rows_fall_back, test_meeting_filter, test_graph_only_mode, test_malformed_llm_output,
         test_write_clause_precheck, test_run_query_stops_at_a_write,
         test_live_cypher_hit, test_live_cypher_miss, test_live_generated_write_is_rejected])
