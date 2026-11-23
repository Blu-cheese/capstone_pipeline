"""
Frozen-stats assertion (spec §2.3, §2.7). Needs the live graph.

    app/backend/venv/bin/python -m app.backend.tests.test_frozen_stats
"""
import copy

from .. import db, stats
from ._harness import check, run


def test_live_graph_matches_frozen():
    live = stats.compute_stats()
    frozen = stats.load_frozen()
    diffs = stats.compare_to_frozen(live, frozen)
    check("live graph matches graph_stats_frozen.json (Chunk / MENTIONED_IN excluded)", not diffs, "; ".join(diffs[:5]))
    o = live["overall"]
    check("paper numbers: 362 entities, 469 relations",
          (o["entities"], o["relations"]) == (362, 469), f"{o['entities']}, {o['relations']}")
    check("per meeting 47/96/132/104/90",
          [v["relations"] for v in live["by_meeting"].values()] == [47, 96, 132, 104, 90])
    check("discussed 147/469", o["discussed"] == 147 and o["discussed_share"] == round(147 / 469, 6))
    check("8/8 structural checks", (o["structural_checks"] or {}).get("passed") == 8, str(o["structural_checks"]))
    ex = live["excluded_from_paper_numbers"]
    check("Chunk and MENTIONED_IN present in the DB but excluded",
          ex["labels"].get("Chunk") == 59 and ex["relationship_types"].get("MENTIONED_IN") == 589,
          f"{ex['labels']} {ex['relationship_types']}")
    check(":Meeting / APPEARS_IN untouched (5 / 409)",
          ex["labels"].get("Meeting") == 5 and ex["relationship_types"].get("APPEARS_IN") == 409)


def test_comparison_catches_changes():
    frozen = stats.load_frozen()
    same = copy.deepcopy(frozen)
    same["exported_at"] = "2099-01-01T00:00:00+00:00"
    check("export time is ignored", not stats.compare_to_frozen(same, frozen))

    t = copy.deepcopy(frozen)
    t["overall"]["relations"] = 470
    check("a changed relation count is caught", any("/overall/relations" in d for d in stats.compare_to_frozen(t, frozen)))

    t = copy.deepcopy(frozen)
    t["by_meeting"]["meeting_003"]["relation_types"]["discussed"] += 1
    check("a changed per-meeting type count is caught", bool(stats.compare_to_frozen(t, frozen)))

    t = copy.deepcopy(frozen)
    t["excluded_from_paper_numbers"]["labels"]["Chunk"] = 999
    t["excluded_from_paper_numbers"]["relationship_types"]["MENTIONED_IN"] = 999
    check("Chunk / MENTIONED_IN counts are ignored", not stats.compare_to_frozen(t, frozen))

    t = copy.deepcopy(frozen)
    t["excluded_from_paper_numbers"]["labels"]["Meeting"] = 6
    check("a change to the pre-existing :Meeting nodes is caught", bool(stats.compare_to_frozen(t, frozen)))


def test_provenance_in_place():
    r = db.read("MATCH ()-[r:RELATION]->() RETURN count(r) AS n, "
                "sum(CASE WHEN size(coalesce(r.chunk_ids, [])) >= 1 THEN 1 ELSE 0 END) AS cited")[0]
    check("every RELATION edge has chunk_ids", r["n"] == r["cited"] == 469, str(r))
    c = db.read("MATCH (c:Chunk) RETURN count(c) AS n, min(size(c.embedding)) AS lo, max(size(c.embedding)) AS hi")[0]
    check("59 chunks with 384-dim embeddings", (c["n"], c["lo"], c["hi"]) == (59, 384, 384), str(c))
    idx = db.read("SHOW INDEXES YIELD name, type, state WHERE name = 'chunk_embedding' RETURN type, state")
    check("vector index chunk_embedding ONLINE", idx == [{"type": "VECTOR", "state": "ONLINE"}], str(idx))
    dangling = db.read("MATCH ()-[r:RELATION]->() UNWIND r.chunk_ids AS cid "
                       "OPTIONAL MATCH (c:Chunk {chunk_id: cid}) WITH cid, c WHERE c IS NULL RETURN count(*) AS n")[0]["n"]
    check("every chunk_id resolves to a :Chunk", dangling == 0, str(dangling))


if __name__ == "__main__":
    run([test_live_graph_matches_frozen, test_comparison_catches_changes, test_provenance_in_place])
