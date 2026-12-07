"""
Data for the read endpoints (TRACK_A_UI_SPEC.md §2.5). All Neo4j access is
read-only, and only :Entity / :RELATION / :Chunk / MENTIONED_IN are read; the
5 :Meeting nodes and APPEARS_IN edges are never returned (Gate 1 decision).
Entity types are filtered on e.type, never on labels (22 entities carry two
type labels).
"""
from collections import defaultdict
from typing import Dict, List, Optional

from . import config, db, meetings

# The measured graph's paper numbers, quoted under the stat cards whichever
# graph is live (TRACK_A_UI_FINAL.md section 3.1).
MEASURED = {"entities": 362, "relations": 469, "precision_strict": "14/30", "precision_pct": 47,
            "text": "Measured graph: 362 entities, 469 relations, precision 47% on 30 sampled triples"}

ALIASES_NOTE = ("Not recorded. The entity resolver kept its alias decisions in memory only, and the "
                "raw pre-resolution names were not saved for the 5 frozen meetings.")


def _triple_index() -> Dict:
    return {t.key(): t for t in meetings.all_triples()}


def _key(s, r, o, m, t):
    return (s, r, o, m, round(float(t), 3))


# ------------------------------------------------------------------ meetings

def meeting_list() -> Dict:
    counts = {r["m"]: r for r in db.read(
        "MATCH (e:Entity)-[r:RELATION]-(:Entity) "
        "RETURN r.source_meeting AS m, count(DISTINCT r) AS relations, count(DISTINCT e) AS entities")}
    # OPTIONAL MATCH: on an empty graph a plain MATCH returns no row at all.
    totals = db.read("MATCH (e:Entity) WITH count(e) AS ent "
                     "OPTIONAL MATCH (:Entity)-[r:RELATION]->(:Entity) RETURN ent, count(r) AS rel")[0]
    disc = db.read("MATCH (:Entity)-[r:RELATION]->(:Entity) "
                   "RETURN sum(CASE WHEN r.type = 'discussed' THEN 1 ELSE 0 END) AS d")[0]["d"] or 0
    rows, people = [], set()
    for m in meetings.meeting_ids():
        utts = meetings.utterances(m)
        dur = max((u.end for u in utts), default=0.0)
        smap = meetings.speaker_map(m)
        names = sorted(set(smap.values()))
        people |= set(names)
        c = counts.get(m, {})
        src = meetings.source(m)
        status = ("Reprocessed" if src == "folder" and m in config.FROZEN_MEETINGS
                  else "In graph" if c.get("relations") else "Not in graph")
        rows.append({
            "meeting_id": m, "date": meetings.meeting_date(m), "duration_s": round(dur, 1),
            "duration": meetings.fmt_ts(dur), "speakers": names, "speaker_count": len(names),
            "model": meetings.model_of(m), "relations": c.get("relations", 0),
            "entities": c.get("entities", 0), "chunks": len(meetings.chunks(m)),
            "status": status, "source": src, "frozen": m in config.FROZEN_MEETINGS and src == "frozen",
        })
    return {"meetings": rows,
            "summary": {"meetings": len(rows), "entities": totals["ent"], "relations": totals["rel"],
                        "speakers": len(people), "discussed": disc,
                        "discussed_share": round(disc / totals["rel"], 4) if totals["rel"] else None},
            "graph_name": config.GRAPH_NAME,
            "measured": MEASURED,
            "pipeline": pipeline_summary(totals)}


def pipeline_summary(totals: Dict) -> Dict:
    """The last pipeline run over the frozen meetings, stage by stage, for the
    Meetings screen's tracker card (upload is not built; spec cut order)."""
    import json as _json
    cov = _json.loads(config.COVERAGE.read_text(encoding="utf-8"))
    adh = _json.loads(config.ADHERENCE.read_text(encoding="utf-8"))
    chunks = db.read("OPTIONAL MATCH (c:Chunk) RETURN count(c) AS n")[0]["n"]
    checks = [meetings.parse_check(m) for m in config.FROZEN_MEETINGS]
    return {
        "label": "Last run: the 5 frozen meetings (Aug 31)",
        "stages": [
            {"stage": "diarize", "status": "done", "detail": "5 meetings, 4 speakers each"},
            {"stage": "parse", "status": "done" if all(c["passed"] for c in checks) else "failed",
             "detail": f"{sum(c['utterances'] for c in checks)} speaker turns"},
            {"stage": "extract", "status": "done",
             "detail": f"{cov['windows_extracted']}/{cov['windows_total']} windows, {cov['windows_failed']} failed"},
            {"stage": "resolve", "status": "done",
             "detail": f"{adh['triples_seen']} raw → {len(meetings.all_triples())} triples"},
            # The write stage reports what is actually in Neo4j now, not what was written once.
            ({"stage": "write", "status": "done",
              "detail": f"{totals['ent']} entities, {totals['rel']} relations, {chunks} chunks indexed"}
             if totals["ent"] else
             {"stage": "write", "status": "missing", "detail": "the graph is empty: nothing is in Neo4j"}),
        ],
        "parse_checks": checks,
        "warnings": [c["message"] for c in checks if not c["passed"]],
        "model": adh.get("model"), "adherence_pct": adh.get("adherence_pct"),
    }


def meeting_detail(meeting_id: str, sample_ids: Optional[set] = None,
                   labelled_ids: Optional[set] = None,
                   labels_by_triple: Optional[Dict[str, List[Dict]]] = None) -> Optional[Dict]:
    if meeting_id not in meetings.meeting_ids():
        return None
    frozen_src = meetings.source(meeting_id) == "frozen"
    sample_ids = (sample_ids or set()) if frozen_src else set()   # labels are for frozen triples only
    labelled_ids = labelled_ids or set()
    labels_by_triple = labels_by_triple or {}
    utts = meetings.utterances(meeting_id)
    chunks = meetings.chunks(meeting_id)
    triples = meetings.triples(meeting_id)

    in_chunks = defaultdict(list)
    for c in chunks:
        for i in range(c.utterance_start, c.utterance_end):
            in_chunks[i].append(c.chunk_id)
    by_chunk = defaultdict(list)
    for t in triples:
        for cid in t.chunk_ids:
            by_chunk[cid].append(t.triple_id)

    ent = db.read("""
        MATCH (e:Entity)-[r:RELATION]-(:Entity) WHERE r.source_meeting = $m
        WITH DISTINCT e
        RETURN count(e) AS touched,
               sum(CASE WHEN e.first_meeting = $m THEN 1 ELSE 0 END) AS new,
               sum(CASE WHEN e.first_meeting < $m THEN 1 ELSE 0 END) AS merged""", m=meeting_id)[0]
    sample_here = [t.triple_id for t in triples if t.triple_id in sample_ids]
    dur = max((u.end for u in utts), default=0.0)
    return {
        "meeting_id": meeting_id, "date": meetings.meeting_date(meeting_id),
        "duration_s": round(dur, 1), "duration": meetings.fmt_ts(dur),
        "model": meetings.model_of(meeting_id),
        "source": meetings.source(meeting_id), "labellable": frozen_src,
        "has_audio": audio_path(meeting_id) is not None,
        "speaker_map": meetings.speaker_map(meeting_id),
        "speakers": sorted(set(meetings.speaker_map(meeting_id).values())),
        "stats": {"speaker_turns": len(utts), "triples": len(triples),
                  "entities": ent["touched"], "new_entities": ent["new"], "merged_entities": ent["merged"],
                  "sample_triples": len(sample_here),
                  "reviewed_sample_triples": len([t for t in sample_here if t in labelled_ids])},
        "utterances": [{"index": u.index, "speaker": u.speaker, "speaker_id": u.speaker_id,
                        "start": u.start, "end": u.end, "timestamp": meetings.fmt_ts(u.start),
                        "text": u.text, "chunk_ids": in_chunks[u.index]} for u in utts],
        "chunks": [{"chunk_id": c.chunk_id, "window_index": c.window_index,
                    "utterance_start": c.utterance_start, "utterance_end": c.utterance_end,
                    "start": c.start_ts, "end": c.end_ts,
                    "start_ts": meetings.fmt_ts(c.start_ts), "end_ts": meetings.fmt_ts(c.end_ts),
                    "speakers": c.speakers, "triple_ids": by_chunk[c.chunk_id]} for c in chunks],
        "triples": [{"triple_id": t.triple_id, "subject": t.subject, "subject_type": t.subject_type,
                     "relation": t.relation, "object": t.object, "object_type": t.object_type,
                     "confidence": t.confidence, "utterance_index": t.utterance_index,
                     "speaker": t.speaker, "timestamp": meetings.fmt_ts(t.utterance_time),
                     "utterance_time": t.utterance_time, "chunk_ids": t.chunk_ids,
                     "deadline_date": t.deadline_date or None,
                     "in_sample": t.triple_id in sample_ids,
                     "labels": labels_by_triple.get(t.triple_id, [])} for t in triples],
    }


# --------------------------------------------------------------------- graph

def graph(meeting_ids: Optional[List[str]] = None, types: Optional[List[str]] = None,
          hide_discussed: bool = True, limit: int = config.MAX_GRAPH_NODES) -> Dict:
    all_types = [r["t"] for r in db.read(
        "MATCH (e:Entity) RETURN e.type AS t, count(*) AS c ORDER BY c DESC, t")]
    meeting_ids = meeting_ids or meetings.meeting_ids()
    types = types or all_types
    rows = db.read("""
        MATCH (a:Entity)-[r:RELATION]->(b:Entity)
        WHERE r.source_meeting IN $meetings AND a.type IN $types AND b.type IN $types
        RETURN a.name AS s, a.type AS st, b.name AS o, b.type AS ot, r.type AS rel,
               r.source_meeting AS m, r.utterance_time AS t, r.chunk_ids AS chunk_ids,
               r.confidence AS confidence""", meetings=meeting_ids, types=types)
    hidden = sum(1 for r in rows if r["rel"] == "discussed") if hide_discussed else 0
    if hide_discussed:
        rows = [r for r in rows if r["rel"] != "discussed"]
    idx = _triple_index()

    degree, ntype, nmeet = defaultdict(int), {}, defaultdict(set)
    for r in rows:
        for n, ty in ((r["s"], r["st"]), (r["o"], r["ot"])):
            degree[n] += 1
            ntype[n] = ty
            nmeet[n].add(r["m"])
    nodes_total, edges_total = len(degree), len(rows)
    keep = sorted(degree, key=lambda n: (-degree[n], n))
    capped = len(keep) > limit
    keep = set(keep[:limit])
    edges = []
    for r in rows:
        if r["s"] in keep and r["o"] in keep:
            t = idx.get(_key(r["s"], r["rel"], r["o"], r["m"], r["t"]))
            edges.append({"id": t.triple_id if t else f"{r['m']}:{r['s']}|{r['rel']}|{r['o']}",
                          "source": r["s"], "target": r["o"], "relation": r["rel"],
                          "meeting_id": r["m"], "utterance_time": r["t"],
                          "timestamp": meetings.fmt_ts(r["t"]), "chunk_ids": r["chunk_ids"] or [],
                          "confidence": r["confidence"]})
    nodes = [{"id": n, "name": n, "type": ntype[n], "degree": degree[n], "meetings": sorted(nmeet[n])}
             for n in sorted(keep, key=lambda n: (-degree[n], n))]
    return {"nodes": nodes, "edges": edges,
            "counts": {"nodes_shown": len(nodes), "edges_shown": len(edges),
                       "nodes_total": nodes_total, "edges_total": edges_total,
                       "hidden_discussed": hidden},
            "capped": capped, "cap": limit,
            "cap_notice": (f"Showing the {limit} highest-degree of {nodes_total} entities." if capped else None),
            "filters": {"meetings": meeting_ids, "types": types, "hide_discussed": hide_discussed},
            "available": {"meetings": meetings.meeting_ids(), "types": all_types}}


def entity(name: str) -> Optional[Dict]:
    found = db.read("MATCH (e:Entity {name: $n}) RETURN e.name AS name, e.type AS type, "
                    "e.first_seen AS first_seen, e.last_seen AS last_seen, e.first_meeting AS first_meeting, "
                    "e.last_meeting AS last_meeting, e.resolved_date AS resolved_date", n=name)
    if not found:
        return None
    e = found[0]
    rows = db.read("""
        MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE a.name = $n OR b.name = $n
        RETURN a.name AS s, a.type AS st, b.name AS o, b.type AS ot, r.type AS rel,
               r.source_meeting AS m, r.utterance_time AS t, r.chunk_ids AS chunk_ids
        ORDER BY r.stated_at""", n=name)
    idx = _triple_index()
    edges = []
    for r in rows:
        t = idx.get(_key(r["s"], r["rel"], r["o"], r["m"], r["t"]))
        out = r["s"] == name
        edges.append({"triple_id": t.triple_id if t else None,
                      "direction": "self" if r["s"] == r["o"] else ("out" if out else "in"),
                      "relation": r["rel"], "other": r["o"] if out else r["s"],
                      "other_type": r["ot"] if out else r["st"], "meeting_id": r["m"],
                      "timestamp": meetings.fmt_ts(r["t"]), "utterance_time": r["t"],
                      "speaker": t.speaker if t else None, "chunk_ids": r["chunk_ids"] or []})
    chunks = db.read("""
        MATCH (:Entity {name: $n})-[:MENTIONED_IN]->(c:Chunk)
        RETURN c.chunk_id AS chunk_id, c.meeting_id AS meeting_id, c.window_index AS window_index,
               c.start_ts AS start, c.end_ts AS end, c.speakers AS speakers
        ORDER BY c.meeting_id, c.window_index""", n=name)
    for c in chunks:
        c["start_ts"], c["end_ts"] = meetings.fmt_ts(c["start"]), meetings.fmt_ts(c["end"])
    ms = {x["meeting_id"] for x in edges}
    frozen = all(m in config.FROZEN_MEETINGS and meetings.source(m) == "frozen" for m in ms)
    aliases = sorted({a for m in ms if meetings.source(m) == "folder"
                      for a, c in _folder_aliases(m).items() if c == e.get("name")})
    return {**e, "aliases": None if frozen else aliases,
            "aliases_recorded": not frozen, "aliases_note": ALIASES_NOTE if frozen else None,
            "meetings": sorted({x["meeting_id"] for x in edges}), "edges": edges, "chunks": chunks}


def chunk_detail(chunk_id: str) -> Optional[Dict]:
    c = meetings.chunk_by_id(chunk_id)
    if c is None:
        return None
    utts = meetings.utterances(c.meeting_id)[c.utterance_start:c.utterance_end]
    return {"chunk_id": c.chunk_id, "meeting_id": c.meeting_id, "window_index": c.window_index,
            "start_ts": meetings.fmt_ts(c.start_ts), "end_ts": meetings.fmt_ts(c.end_ts),
            "speakers": c.speakers,
            "utterances": [{"index": u.index, "speaker": u.speaker, "timestamp": meetings.fmt_ts(u.start),
                            "text": u.text} for u in utts],
            "triple_ids": [t.triple_id for t in meetings.triples(c.meeting_id) if c.chunk_id in t.chunk_ids]}


def _folder_aliases(meeting_id: str) -> Dict[str, str]:
    import json as _json
    p = meetings.folder(meeting_id) / "aliases.json"
    return _json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def audio_path(meeting_id: str):
    """The meeting's audio file, if there is one on this machine (extra: audio player)."""
    if meetings.source(meeting_id) == "folder":
        for p in sorted(meetings.folder(meeting_id).glob("audio.*")):
            return p
        # a reprocessed frozen meeting reuses the frozen transcript, so its audio too
    p = config.AUDIO_DIR / f"{meeting_id}.mp3"
    return p if meeting_id in config.FROZEN_MEETINGS and p.exists() else None


def health() -> Dict:
    version = db.ping()
    from . import embeddings
    out = {"backend": "ok", "graph_name": config.GRAPH_NAME,
           "neo4j": {"reachable": version is not None, "version": version},
           # Run 3: transcript search needs MiniLM in memory; loading it can take minutes on this Mac.
           "retrieval_model_loaded": embeddings.loaded()}
    if version:
        try:
            out["graph"] = db.read("MATCH (e:Entity) WITH count(e) AS ent "
                                   "OPTIONAL MATCH (c:Chunk) RETURN ent AS entities, count(c) AS chunks")[0]
        except Exception:
            out["graph"] = None
    return out
