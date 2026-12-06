"""
The parts of an upload job that touch the outside world (TRACK_A_UI_FINAL.md
run 1, Phase 3): models, diarization, the existing graph, the graph write and
the meeting's folder. jobs.py calls these through a Deps object, so the tests
replace every one of them with a fake (no LLM, no diarization, no write).

The graph write is one transaction: optionally delete the meeting being
replaced (demo copy only, guards.py), write the triples with the CLI's own
statement (KnowledgeGraph.triple_statement), the :Chunk nodes with MiniLM
embeddings, r.chunk_ids and MENTIONED_IN, then check the counts. Any failure
rolls the whole meeting back, so nothing is half written.
"""
import json
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import config, db, guards, meetings


# -------------------------------------------------------------------- models

def ollama_up(timeout: float = 0.5) -> bool:
    """True if a local Ollama server answers (a local HTTP call, not an LLM call)."""
    try:
        with urllib.request.urlopen(config.OLLAMA_TAGS_URL, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def models() -> List[Dict]:
    """The upload form's model list. A local model is listed but unavailable
    unless its server answers."""
    up = None
    out = []
    for m in config.MODELS:
        available, why = True, None
        if m.get("local"):
            up = ollama_up() if up is None else up
            available = up
            why = None if up else "the local Ollama server is not running"
        out.append({"id": m["id"], "label": m["label"], "note": m.get("note"),
                    "default": bool(m.get("default")), "available": available, "unavailable_reason": why})
    return out


def model_config(model_id: str) -> Dict:
    for m in config.MODELS:
        if m["id"] == model_id:
            return m
    raise KeyError(model_id)


def make_extractor(model_id: str):
    """The CLI's LLMExtractor (constrained mode, frozen prompt), for any listed model."""
    from extractors.llm_extractor import LLMExtractor
    m = model_config(model_id)
    kw = dict(model=model_id, constrained=True, request_delay=config.EXTRACT_REQUEST_DELAY_S)
    if m.get("base_url"):
        kw.update(base_url=m["base_url"], api_key=m.get("api_key", ""))
    if m.get("request_extra"):
        kw["extra_body"] = m["request_extra"]
    if m.get("max_tokens"):
        kw["max_tokens"] = m["max_tokens"]
    return LLMExtractor(**kw)


# --------------------------------------------------------------- diarization

def memory_pressure_red() -> bool:
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out or 0) >= 4
    except Exception:
        return False


def diarize(audio: Path, workdir: Path) -> Path:
    """Run whisper-diarization on a copy of the audio in the job folder (it
    writes .srt / .txt next to its input and temp_outputs_<pid> in its cwd).
    Returns the .srt. Refuses to start when memory pressure is red."""
    if memory_pressure_red():
        raise RuntimeError("memory pressure is critical; close other apps and retry the upload")
    cmd = [config.DIARIZE_PYTHON, str(config.DIARIZE_SCRIPT), "-a", audio.name, *config.DIARIZE_ARGS]
    r = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=config.DIARIZE_TIMEOUT_S)
    srt = workdir / (audio.stem + ".srt")
    if r.returncode != 0 or not srt.exists():
        raise RuntimeError(f"diarization failed (exit {r.returncode}): {(r.stderr or r.stdout)[-600:]}")
    return srt


# ------------------------------------------------------------ existing graph

def existing_meetings() -> List[str]:
    return [r["m"] for r in db.read(
        "MATCH (:Entity)-[r:RELATION]->(:Entity) RETURN DISTINCT r.source_meeting AS m") if r["m"]]


def existing_entities() -> List[Tuple[str, str]]:
    return [(r["n"], r["t"] or "") for r in db.read("MATCH (e:Entity) RETURN e.name AS n, e.type AS t")]


def seed_resolver(resolver, entities: List[Tuple[str, str]]) -> None:
    """Teach the resolver the graph's existing names, so a lone new meeting
    merges onto them (the Aug 31 CLI run resolved all 5 meetings in one
    process and had them in memory)."""
    for name, etype in entities:
        if name:
            resolver.add_alias(name, name)
            if etype:
                resolver.entity_types[name] = etype


def resolver_aliases(resolver) -> Dict[str, str]:
    """Alias decisions worth showing ('merged aliases'): alias -> canonical,
    where the alias is not just the canonical name."""
    return {a: c for a, c in sorted(resolver.aliases.items()) if a != c.lower().strip()}


# ------------------------------------------------------------------- writing

def delete_meetings(tx, meeting_ids: List[str]) -> Dict:
    """Delete the meetings' RELATION edges and :Chunk nodes (with their
    MENTIONED_IN edges), then the entities those meetings touched that are left
    with no RELATION and no MENTIONED_IN. Entities the meetings never touched
    are left alone, even if they are isolated (run 2: the earlier version
    deleted every isolated entity in the graph)."""
    ms = list(meeting_ids)
    touched = tx.run("""
        CALL () { MATCH (e:Entity)-[r:RELATION]-(:Entity) WHERE r.source_meeting IN $ms RETURN e
               UNION
               MATCH (e:Entity)-[:MENTIONED_IN]->(k:Chunk) WHERE k.meeting_id IN $ms RETURN e }
        RETURN collect(DISTINCT e.name) AS names""", ms=ms).single()["names"]
    r = tx.run("MATCH (:Entity)-[r:RELATION]->(:Entity) WHERE r.source_meeting IN $ms DELETE r RETURN count(*) AS n",
               ms=ms).single()["n"]
    mi = tx.run("MATCH (:Entity)-[m:MENTIONED_IN]->(k:Chunk) WHERE k.meeting_id IN $ms RETURN count(m) AS n",
                ms=ms).single()["n"]
    k = tx.run("MATCH (k:Chunk) WHERE k.meeting_id IN $ms DETACH DELETE k RETURN count(*) AS n", ms=ms).single()["n"]
    e = tx.run("MATCH (e:Entity) WHERE e.name IN $names AND NOT (e)-[:RELATION]-() AND NOT (e)-[:MENTIONED_IN]->() "
               "DETACH DELETE e RETURN count(*) AS n", names=touched).single()["n"]
    return {"relations_deleted": r, "chunks_deleted": k, "mentions_deleted": mi,
            "entities_touched": len(touched), "entities_deleted": e}


def _delete_meeting(tx, meeting_id: str) -> Dict:
    return delete_meetings(tx, [meeting_id])


def write_meeting(meeting_id: str, meeting_date: str, triples, chunk_rows: List[Dict],
                  triple_chunks: List[List[str]], replace: bool) -> Dict:
    """Write one meeting in one transaction. `triples` are resolved pipeline
    Triples; triple_chunks[i] are the chunk ids triple i came from."""
    from graph.neo4j_graph import KnowledgeGraph
    guards.check_meeting_write(meeting_id, replace, existing_meetings())
    stmt = KnowledgeGraph(config.NEO4J_URI, config.NEO4J_USER, "").triple_statement
    ingested_at = datetime.now().isoformat()

    def tx_fn(tx):
        out = _delete_meeting(tx, meeting_id) if replace else {}
        for t in triples:
            cypher, params = stmt(t, meeting_id, meeting_date, ingested_at)
            tx.run(cypher, **params)
        n = tx.run("MATCH (:Entity)-[r:RELATION {source_meeting: $m}]->(:Entity) RETURN count(r) AS n",
                   m=meeting_id).single()["n"]
        if n != len(triples):
            raise RuntimeError(f"wrote {n} edges for {meeting_id}, expected {len(triples)}")
        tx.run("""
            UNWIND $chunks AS c
            MERGE (k:Chunk {chunk_id: c.chunk_id})
            SET k.meeting_id = c.meeting_id, k.window_index = c.window_index,
                k.utterance_start = c.utterance_start, k.utterance_end = c.utterance_end,
                k.speakers = c.speakers, k.speaker_ids = c.speaker_ids,
                k.start_ts = c.start_ts, k.end_ts = c.end_ts, k.text = c.text,
                k.embedding = c.embedding, k.embedding_model = c.embedding_model""", chunks=chunk_rows)
        rows = [{"subject": t.subject, "relation": t.relation, "object": t.object,
                 "utterance_time": t.timestamp, "chunk_ids": cids}
                for t, cids in zip(triples, triple_chunks)]
        cited = tx.run("""
            UNWIND $rows AS t
            MATCH (a:Entity {name: t.subject})-[r:RELATION]->(b:Entity {name: t.object})
            WHERE r.type = t.relation AND r.source_meeting = $m
              AND abs(r.utterance_time - t.utterance_time) < 0.0005
            SET r.chunk_ids = t.chunk_ids
            WITH t, a, b
            UNWIND t.chunk_ids AS cid
            MATCH (k:Chunk {chunk_id: cid})
            MERGE (a)-[:MENTIONED_IN]->(k)
            MERGE (b)-[:MENTIONED_IN]->(k)
            RETURN count(*) AS n""", rows=rows, m=meeting_id).single()["n"]
        k = tx.run("MATCH (k:Chunk {meeting_id: $m}) RETURN count(k) AS n", m=meeting_id).single()["n"]
        if k != len(chunk_rows):
            raise RuntimeError(f"wrote {k} chunks for {meeting_id}, expected {len(chunk_rows)}")
        out.update(relations=n, chunks=k, cited_links=cited)
        return out

    with db.get_driver().session() as s:
        return s.execute_write(tx_fn)


def chunk_rows(chunks, vectors, model_name: str) -> List[Dict]:
    return [{"chunk_id": c.chunk_id, "meeting_id": c.meeting_id, "window_index": c.window_index,
             "utterance_start": c.utterance_start, "utterance_end": c.utterance_end,
             "speakers": c.speakers, "speaker_ids": c.speaker_ids, "start_ts": c.start_ts,
             "end_ts": c.end_ts, "text": c.text, "embedding": list(v), "embedding_model": model_name}
            for c, v in zip(chunks, vectors)]


# -------------------------------------------------------------------- folder

def save_folder(meeting_id: str, staging: Path, manifest: Dict) -> Path:
    """Copy the staged files into results/track_a/meetings/<graph>/<id>/ and
    write meeting.json last: the folder only counts once meeting.json exists."""
    dest = meetings.folder(meeting_id)
    guards.check_output_path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in staging.iterdir():
        if f.is_file():
            shutil.copyfile(f, dest / f.name)
    (dest / "meeting.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dest


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
