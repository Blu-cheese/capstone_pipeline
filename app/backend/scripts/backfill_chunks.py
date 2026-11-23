"""
Backfill provenance for the 5 frozen meetings (TRACK_A_UI_SPEC.md §2.3),
without re-extraction:

  - one :Chunk per extraction window (59), rebuilt from the .srt files, with a
    MiniLM embedding
  - r.chunk_ids on every :RELATION edge (each frozen triple cites one window)
  - (:Entity)-[:MENTIONED_IN]->(:Chunk) for both endpoints of every triple
  - UNIQUE constraint on Chunk.chunk_id, vector index chunk_embedding
    (384 dims, cosine)

then asserts the frozen statistics still hold with chunks excluded, and exits
non-zero if they don't.

    python -m app.backend.scripts.backfill_chunks            # dry run: checks only
    python -m app.backend.scripts.backfill_chunks --write

Safety: every check runs before anything is written; all data writes happen in
ONE transaction that rolls back on any count mismatch; re-running is a no-op
(MERGE). Take and verify a dump first (config.DUMP).
"""
import argparse
import hashlib
import sys

from .. import config, db, embeddings, meetings, stats

VECTOR_INDEX = "chunk_embedding"


def sha256(path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:          # binary: no encoding applies
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def preflight():
    # 1. the dump exists and is the verified one
    if not config.DUMP.exists() or sha256(config.DUMP) != config.DUMP_SHA256:
        sys.exit(f"dump missing or changed: {config.DUMP}")
    print(f"dump ok: {config.DUMP.name}")

    # 2. graph matches the frozen numbers before we touch it
    stats.assert_frozen(run_checks=False)
    print("frozen stats hold before backfill")

    # 3. windows rebuild exactly, every triple cites one window and one utterance
    rep = meetings.verify_windows()
    for m, r in rep.items():
        print(f"{m}: windows={r['windows']} triples={r['triples']} window_matched={r['window_matched']} "
              f"utterance_matched={r['utterance_matched']} windows_without_triples={r['windows_without_triples']}")
        if r["window_matched"] != r["triples"] or r["utterance_matched"] != r["triples"]:
            sys.exit(f"{m}: not every triple maps to a rebuilt window and utterance; refusing to backfill")
    n_chunks = sum(r["windows"] for r in rep.values())
    if n_chunks != 59:
        sys.exit(f"expected 59 windows, rebuilt {n_chunks}")

    # 4. every file triple joins to exactly one DB edge, and vice versa
    rows = db.read("MATCH (a:Entity)-[r:RELATION]->(b:Entity) "
                   "RETURN a.name AS s, r.type AS r, b.name AS o, r.source_meeting AS m, r.utterance_time AS t")
    db_keys = [(x["s"], x["r"], x["o"], x["m"], round(float(x["t"]), 3)) for x in rows]
    file_keys = [t.key() for t in meetings.all_triples()]
    if len(set(db_keys)) != len(db_keys) or len(set(file_keys)) != len(file_keys) or set(db_keys) != set(file_keys):
        sys.exit("DB edges and file triples no longer join 1:1; refusing to backfill")
    print(f"DB edges join 1:1 to file triples: {len(db_keys)}")


def build_payload():
    chunks = [c for m in config.FROZEN_MEETINGS for c in meetings.chunks(m)]
    vecs = embeddings.embed([c.embed_text for c in chunks])
    chunk_rows = [{
        "chunk_id": c.chunk_id, "meeting_id": c.meeting_id, "window_index": c.window_index,
        "utterance_start": c.utterance_start, "utterance_end": c.utterance_end,
        "speakers": c.speakers, "speaker_ids": c.speaker_ids,
        "start_ts": c.start_ts, "end_ts": c.end_ts, "text": c.text,
        "embedding": v, "embedding_model": embeddings.MODEL_NAME,
    } for c, v in zip(chunks, vecs)]
    triple_rows = [{"subject": t.subject, "relation": t.relation, "object": t.object,
                    "meeting": t.meeting_id, "utterance_time": t.utterance_time,
                    "chunk_ids": t.chunk_ids} for t in meetings.all_triples()]
    mentioned = {(t.subject, c) for t in meetings.all_triples() for c in t.chunk_ids} | \
                {(t.object, c) for t in meetings.all_triples() for c in t.chunk_ids}
    return chunk_rows, triple_rows, len(mentioned)


def write(chunk_rows, triple_rows, n_mentioned):
    db.write("CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS "
             "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE")

    def tx_fn(tx):
        n = tx.run("""
            UNWIND $chunks AS c
            MERGE (k:Chunk {chunk_id: c.chunk_id})
            SET k.meeting_id = c.meeting_id, k.window_index = c.window_index,
                k.utterance_start = c.utterance_start, k.utterance_end = c.utterance_end,
                k.speakers = c.speakers, k.speaker_ids = c.speaker_ids,
                k.start_ts = c.start_ts, k.end_ts = c.end_ts, k.text = c.text,
                k.embedding = c.embedding, k.embedding_model = c.embedding_model
            RETURN count(k) AS n""", chunks=chunk_rows).single()["n"]
        if n != len(chunk_rows):
            raise RuntimeError(f"chunk write count {n} != {len(chunk_rows)}")

        n = tx.run("""
            UNWIND $triples AS t
            MATCH (a:Entity {name: t.subject})-[r:RELATION]->(b:Entity {name: t.object})
            WHERE r.type = t.relation AND r.source_meeting = t.meeting
              AND abs(r.utterance_time - t.utterance_time) < 0.0005
            SET r.chunk_ids = t.chunk_ids
            WITH t, a, b
            UNWIND t.chunk_ids AS cid
            MATCH (k:Chunk {chunk_id: cid})
            MERGE (a)-[:MENTIONED_IN]->(k)
            MERGE (b)-[:MENTIONED_IN]->(k)
            RETURN count(*) AS n""", triples=triple_rows).single()["n"]
        if n != len(triple_rows):
            raise RuntimeError(f"edge update count {n} != {len(triple_rows)}")

        m = tx.run("MATCH (:Entity)-[x:MENTIONED_IN]->(:Chunk) RETURN count(x) AS n").single()["n"]
        if m != n_mentioned:
            raise RuntimeError(f"MENTIONED_IN count {m} != expected {n_mentioned}")
        e = tx.run("MATCH ()-[r:RELATION]->() WHERE r.chunk_ids IS NULL OR size(r.chunk_ids) = 0 "
                   "RETURN count(r) AS n").single()["n"]
        if e:
            raise RuntimeError(f"{e} RELATION edges left without chunk_ids")
        return n, m

    with db.get_driver().session() as s:
        n_edges, n_ment = s.execute_write(tx_fn)
    print(f"wrote {len(chunk_rows)} :Chunk, chunk_ids on {n_edges} edges, {n_ment} MENTIONED_IN")

    db.write(f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:Chunk) ON (c.embedding) "
             "OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}}")
    db.write("CALL db.awaitIndexes(120)")
    idx = db.read("SHOW INDEXES YIELD name, type, state, labelsOrTypes, properties "
                  "WHERE name = $n RETURN name, type, state, labelsOrTypes, properties", n=VECTOR_INDEX)
    print(f"vector index: {idx}")
    if not idx or idx[0]["state"] != "ONLINE":
        sys.exit("vector index not ONLINE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write to Neo4j (default: dry run)")
    args = ap.parse_args()

    existing = db.read("MATCH (c:Chunk) RETURN count(c) AS n")[0]["n"] if \
        "Chunk" in {r["label"] for r in db.read("CALL db.labels()")} else 0
    print(f"existing :Chunk nodes: {existing}")

    preflight()
    chunk_rows, triple_rows, n_mentioned = build_payload()
    print(f"payload: {len(chunk_rows)} chunks ({len(chunk_rows[0]['embedding'])}-dim), "
          f"{len(triple_rows)} triples, {n_mentioned} expected MENTIONED_IN")
    if not args.write:
        print("dry run: nothing written")
        return

    write(chunk_rows, triple_rows, n_mentioned)

    diffs = stats.compare_to_frozen(stats.compute_stats(), stats.load_frozen())
    if diffs:
        print("STOP: frozen stats no longer hold after backfill:\n  " + "\n  ".join(diffs))
        sys.exit(1)
    print("frozen stats hold after backfill (Chunk / MENTIONED_IN excluded)")


if __name__ == "__main__":
    main()
