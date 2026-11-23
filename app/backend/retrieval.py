"""
Transcript retrieval over :Chunk embeddings (spec §2.4, fallback path).

Similarities are reported as raw cosine. Neo4j's vector index returns
score = (1 + cos) / 2 for the cosine function, so cos = 2 * score - 1.
"""
from typing import Dict, List, Optional, Tuple

from . import config, db, embeddings


def to_cosine(score: float) -> float:
    return round(2.0 * score - 1.0, 4)


def similarities(question: str, meeting_ids: List[str]) -> Dict[str, List[Tuple[str, float]]]:
    """Every chunk of the given meetings, ranked by cosine similarity to the question."""
    vec = embeddings.embed([question])[0]
    n = db.read("MATCH (c:Chunk) RETURN count(c) AS n")[0]["n"]
    rows = db.read(
        "CALL db.index.vector.queryNodes($index, $k, $v) YIELD node, score "
        "WHERE node.meeting_id IN $meetings "
        "RETURN node.chunk_id AS chunk_id, node.meeting_id AS meeting_id, score",
        index=config.VECTOR_INDEX, k=max(n, 1), v=vec, meetings=meeting_ids)
    out: Dict[str, List[Tuple[str, float]]] = {m: [] for m in meeting_ids}
    for r in rows:
        out[r["meeting_id"]].append((r["chunk_id"], to_cosine(r["score"])))
    for m in out:
        out[m].sort(key=lambda x: -x[1])
    return out


def retrieve(question: str, meeting_ids: List[str], floor: Optional[float] = None,
             k: int = config.TOP_K_PER_MEETING) -> Dict[str, Dict]:
    """
    Top-k chunks per meeting with cosine >= floor. Every meeting appears in
    the result, with best_similarity, so a meeting with nothing above the
    floor can be reported as "no match" instead of silently dropped.
    """
    floor = config.SIMILARITY_FLOOR if floor is None else floor
    if floor is None:
        raise RuntimeError("SIMILARITY_FLOOR is not set; tune it first (spec §2.4)")
    ranked = similarities(question, meeting_ids)
    return {m: {"chunks": [(cid, s) for cid, s in ranked[m][:k] if s >= floor],
                "best_similarity": ranked[m][0][1] if ranked[m] else None}
            for m in meeting_ids}
