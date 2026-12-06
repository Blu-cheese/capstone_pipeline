"""
Read endpoints and /health against the live graph (spec §2.5).

    app/backend/venv/bin/python -m app.backend.tests.test_api
"""
from fastapi.testclient import TestClient

from .. import db
from ..main import app
from ._harness import check, run

c = TestClient(app)


def test_health_and_meetings():
    h = c.get("/health").json()
    check("health: backend ok, Neo4j reachable", h["backend"] == "ok" and h["neo4j"]["reachable"], str(h))
    m = c.get("/meetings").json()
    check("meetings: summary 5 / 362 / 469 / 7 speakers",
          {k: m["summary"][k] for k in ("meetings", "entities", "relations", "speakers")}
          == {"meetings": 5, "entities": 362, "relations": 469, "speakers": 7}, str(m["summary"]))
    check("meetings: per-meeting relations match the frozen counts",
          [x["relations"] for x in m["meetings"]] == [47, 96, 132, 104, 90])
    check("meetings: dates and durations filled", all(x["date"] and x["duration"] for x in m["meetings"]))
    p = m["pipeline"]
    check("meetings: pipeline summary has 5 stages, all done, parse checks passed",
          [s["stage"] for s in p["stages"]] == ["diarize", "parse", "extract", "resolve", "write"]
          and all(s["status"] == "done" for s in p["stages"]) and all(c["passed"] for c in p["parse_checks"])
          and not p["warnings"], str(p)[:300])


def test_meeting_detail():
    d = c.get("/meetings/meeting_002").json()
    check("detail: 110 utterances, 11 chunks, 96 triples",
          (len(d["utterances"]), len(d["chunks"]), len(d["triples"])) == (110, 11, 96))
    check("detail: every triple cites a chunk and a speaker",
          all(t["chunk_ids"] and t["speaker"] for t in d["triples"]))
    check("detail: speakers are names, not SPEAKER_n", not any(u["speaker"].startswith("SPEAKER") for u in d["utterances"]))
    check("detail: sample triples marked (6 in meeting_002)", sum(t["in_sample"] for t in d["triples"]) == 6)
    check("detail: unknown meeting 404", c.get("/meetings/meeting_099").status_code == 404)


def test_graph():
    entity_names = {r["n"] for r in db.read("MATCH (e:Entity) RETURN e.name AS n")}
    g = c.get("/graph").json()
    check("graph: hide discussed on by default, hidden count 147",
          g["filters"]["hide_discussed"] is True and g["counts"]["hidden_discussed"] == 147, str(g["counts"]))
    check("graph: no discussed edge shown", not any(e["relation"] == "discussed" for e in g["edges"]))
    full = c.get("/graph?hide_discussed=false").json()
    check("graph: all 362 entities and 469 relations without filters",
          (full["counts"]["nodes_total"], full["counts"]["edges_total"]) == (362, 469), str(full["counts"]))
    check("graph: every node is an :Entity (no :Meeting, no :Chunk)", {n["name"] for n in full["nodes"]} <= entity_names)
    check("graph: edges are RELATION triples with ids", all(e["id"].count(":t") == 1 for e in full["edges"]))
    p = c.get("/graph?types=PERSON&hide_discussed=false").json()
    check("graph: type filter uses e.type", all(n["type"] == "PERSON" for n in p["nodes"]))
    capped = c.get("/graph?limit=40").json()
    check("graph: cap reported", capped["capped"] and capped["counts"]["nodes_shown"] == 40 and capped["cap_notice"])
    check("graph: unknown meeting is a 400", c.get("/graph?meetings=meeting_099").status_code == 400)


def test_entity_and_chunk():
    e = c.get("/entities/Bosch").json()
    check("entity: meetings, edges, chunks", e["meetings"] and e["edges"] and e["chunks"], str(e)[:200])
    check("entity: aliases 'not recorded' on the frozen meetings",
          e["aliases"] is None and e["aliases_recorded"] is False and "Not recorded" in e["aliases_note"])
    check("entity: 404 for unknown", c.get("/entities/No Such Entity").status_code == 404)
    ch = c.get("/chunks/meeting_004:w01").json()
    check("chunk: utterances and triples", len(ch["utterances"]) == 15 and ch["triple_ids"], str(len(ch["utterances"])))


def test_labels_endpoints():
    o = c.get("/labels/options").json()
    check("label options: 3 judgements, 9 error types incl. speaker misattribution",
          len(o["judgements"]) == 3 and len(o["error_types"]) == 9
          and any(e["id"] == "speaker_misattribution" for e in o["error_types"]))
    s = c.get("/labels/sample").json()
    check("label sample: 30, committed", s["n"] == 30 and s["committed"] is True)
    bad = c.post("/labels", json={"triple_id": "meeting_001:t999", "judgement": "correct", "annotator": "x"})
    check("POST /labels: unknown triple is a 404 and writes nothing", bad.status_code == 404)


if __name__ == "__main__":
    run([test_health_and_meetings, test_meeting_detail, test_graph, test_entity_and_chunk, test_labels_endpoints])
