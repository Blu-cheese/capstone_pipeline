"""
Frozen Track A graph statistics (TRACK_A_UI_SPEC.md §0, §2.3).

compute_stats() reads the live graph (read-only) and returns the paper
numbers: :Entity nodes and :RELATION edges only. compare_to_frozen() checks a
live export against results/track_a/graph_stats_frozen.json, ignoring the
fields that legitimately change (export time) and anything the Track A app
adds (:Chunk nodes, MENTIONED_IN edges).

The 5 :Meeting nodes and their APPEARS_IN edges predate this app and were not
created by pipeline code. They are recorded under excluded_from_paper_numbers
and never counted.
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional

from . import config, db

# Labels / relationship types added by the Track A app. Excluded from the
# frozen comparison by spec §2.3.
APP_LABELS = {"Chunk"}
APP_REL_TYPES = {"MENTIONED_IN"}

QUERIES = {
    "version": "CALL dbms.components() YIELD name, versions, edition RETURN versions[0] AS v, edition AS e",
    "entities": "MATCH (e:Entity) WHERE e.first_meeting IN $f RETURN count(e) AS c",
    "relations": "MATCH (:Entity)-[r:RELATION]->(:Entity) WHERE r.source_meeting IN $f RETURN count(r) AS c",
    "rel_by_meeting": "MATCH (:Entity)-[r:RELATION]->(:Entity) WHERE r.source_meeting IN $f RETURN r.source_meeting AS m, count(*) AS c ORDER BY m",
    "rel_type_overall": "MATCH (:Entity)-[r:RELATION]->(:Entity) WHERE r.source_meeting IN $f RETURN r.type AS t, count(*) AS c ORDER BY c DESC, t",
    "rel_type_by_meeting": "MATCH (:Entity)-[r:RELATION]->(:Entity) WHERE r.source_meeting IN $f RETURN r.source_meeting AS m, r.type AS t, count(*) AS c ORDER BY m, c DESC, t",
    "entities_by_meeting": "MATCH (e:Entity)-[r:RELATION]-(:Entity) WHERE r.source_meeting IN $f RETURN r.source_meeting AS m, count(DISTINCT e) AS c ORDER BY m",
    "new_entities_by_meeting": "MATCH (e:Entity) WHERE e.first_meeting IN $f RETURN e.first_meeting AS m, count(*) AS c ORDER BY m",
    "entity_type": "MATCH (e:Entity) WHERE e.first_meeting IN $f RETURN e.type AS t, count(*) AS c ORDER BY c DESC, t",
    "multi_meeting_entities": "MATCH (e:Entity)-[r:RELATION]-() WHERE r.source_meeting IN $f WITH e, count(DISTINCT r.source_meeting) AS n WHERE n > 1 RETURN n, count(*) AS c ORDER BY n DESC",
    "speaker_placeholders": "MATCH (e:Entity) WHERE e.first_meeting IN $f AND e.name =~ '(?i)speaker.*' RETURN count(e) AS c",
    "isolated_entities": "MATCH (e:Entity) WHERE e.first_meeting IN $f AND NOT (e)-[:RELATION]-() RETURN count(e) AS c",
    "meeting_dates": "MATCH (:Entity)-[r:RELATION]->(:Entity) WHERE r.source_meeting IN $f RETURN r.source_meeting AS m, collect(DISTINCT r.meeting_date) AS d ORDER BY m",
    "ingested_at_range": "MATCH ()-[r:RELATION]->() WHERE r.source_meeting IN $f RETURN min(r.ingested_at) AS lo, max(r.ingested_at) AS hi",
    "other_labels": "MATCH (n) WHERE NOT n:Entity UNWIND labels(n) AS l RETURN l, count(*) AS c ORDER BY l",
    "other_rel_types": "MATCH ()-[r]->() WHERE type(r) <> 'RELATION' RETURN type(r) AS t, count(*) AS c ORDER BY t",
}


def _structural_checks() -> Dict:
    """Re-run the 8 checks in benchmarks/report_graph.py (read-only) against the live graph.
    The connection goes to the subprocess through its environment, never its
    arguments, so the password does not appear in the process list."""
    env = {**os.environ, "NEO4J_URI": config.NEO4J_URI, "NEO4J_USER": config.NEO4J_USER,
           "NEO4J_PASSWORD": config.NEO4J_PASSWORD}
    rg = subprocess.run(
        [sys.executable, "benchmarks/report_graph.py"],
        capture_output=True, text=True, cwd=config.REPO, env=env)
    checks = re.findall(r"^\s+(PASS|FAIL)\s+(.+?)\s{2}\(", rg.stdout, re.M)
    tally = re.search(r"(\d+) passed, (\d+) failed", rg.stdout)
    return {
        "passed": int(tally.group(1)) if tally else None,
        "failed": int(tally.group(2)) if tally else None,
        "checks": [{"result": a, "name": b} for a, b in checks],
        "source": "benchmarks/report_graph.py against the live graph",
    }


def compute_stats(run_checks: bool = True, meetings: Optional[List[str]] = None) -> Dict:
    """Paper numbers for the frozen meetings only: every :RELATION query is
    filtered to r.source_meeting IN $f and every :Entity query to
    e.first_meeting IN $f, so a sixth meeting (or a reprocessed one on the
    demo copy) cannot move them. `meetings` overrides $f for tests."""
    f = list(config.FROZEN_MEETINGS if meetings is None else meetings)
    r = {k: db.read(q, f=f) for k, q in QUERIES.items()}
    n_rel = r["relations"][0]["c"]
    overall_types = {x["t"]: x["c"] for x in r["rel_type_overall"]}

    by_meeting = {}
    for x in r["rel_by_meeting"]:
        m = x["m"]
        types = {y["t"]: y["c"] for y in r["rel_type_by_meeting"] if y["m"] == m}
        disc = types.get("discussed", 0)
        by_meeting[m] = {
            "relations": x["c"],
            "entities_touched": next(y["c"] for y in r["entities_by_meeting"] if y["m"] == m),
            "entities_first_seen": next((y["c"] for y in r["new_entities_by_meeting"] if y["m"] == m), 0),
            "meeting_date": next(y["d"] for y in r["meeting_dates"] if y["m"] == m),
            "relation_types": types,
            "discussed": disc,
            "discussed_share": round(disc / x["c"], 6),
        }

    adherence = json.loads(config.ADHERENCE.read_text(encoding="utf-8"))
    coverage = json.loads(config.COVERAGE.read_text(encoding="utf-8"))
    disc = overall_types.get("discussed", 0)

    return {
        "_note": ("Frozen Track A graph statistics cited in the paper and report "
                  "(TRACK_A_UI_SPEC.md §0). Counts :Entity nodes and :RELATION edges only. "
                  "Exported read-only from the live graph by "
                  "`python -m app.backend.scripts.export_frozen_stats`; never edit by hand."),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "neo4j": f"{r['version'][0]['v']} {r['version'][0]['e']}",
            "docker_container": "capstone-neo4j (image neo4j:5, data volume 9ab2c81f...)",
            "graph_written_at": r["ingested_at_range"][0],
            "dump_file": str(config.DUMP.relative_to(config.REPO)) + " (gitignored, outside git)",
            "dump_sha256": config.DUMP_SHA256,
            "triple_files": "output/triples_meeting_00{1..5}.json (match the DB edges 1:1)",
            "extraction_model": adherence.get("model"),
        },
        "overall": {
            "meetings": len(by_meeting),
            "entities": r["entities"][0]["c"],
            "relations": n_rel,
            "relation_types": overall_types,
            "discussed": disc,
            "discussed_share": round(disc / n_rel, 6),
            "discussed_share_pct_1dp": round(100 * disc / n_rel, 1),
            "entity_types": {x["t"]: x["c"] for x in r["entity_type"]},
            "entities_in_more_than_one_meeting": sum(x["c"] for x in r["multi_meeting_entities"]),
            "entities_by_meeting_span": {str(x["n"]): x["c"] for x in r["multi_meeting_entities"]},
            "speaker_placeholder_entities": r["speaker_placeholders"][0]["c"],
            "isolated_entities": r["isolated_entities"][0]["c"],
            "taxonomy_adherence_pct": adherence.get("adherence_pct"),
            "taxonomy_adherence_over_raw_triples": adherence.get("triples_seen"),
            "extraction_windows": coverage,
            "structural_checks": _structural_checks() if run_checks else None,
        },
        "by_meeting": by_meeting,
        "excluded_from_paper_numbers": {
            "labels": {x["l"]: x["c"] for x in r["other_labels"]},
            "relationship_types": {x["t"]: x["c"] for x in r["other_rel_types"]},
            "note": ("5 :Meeting nodes and APPEARS_IN edges (one per distinct entity-meeting pair) "
                     "exist in the DB but are not created by any pipeline code. Not part of the "
                     "frozen numbers. :Chunk nodes and MENTIONED_IN edges added by the Track A app "
                     "are excluded as well."),
        },
        "queries": QUERIES,
    }


def comparable(stats: Dict) -> Dict:
    """The part of an export that must not change: paper numbers plus the
    pre-existing non-paper graph objects, minus anything the app adds."""
    ex = stats["excluded_from_paper_numbers"]
    return {
        "overall": stats["overall"],
        "by_meeting": stats["by_meeting"],
        "excluded_labels": {k: v for k, v in ex["labels"].items() if k not in APP_LABELS},
        "excluded_rel_types": {k: v for k, v in ex["relationship_types"].items() if k not in APP_REL_TYPES},
        "graph_written_at": stats["source"]["graph_written_at"],
    }


def _diff(a, b, path="") -> List[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                out.append(f"{path}/{k}: missing live (frozen={b[k]!r})")
            elif k not in b:
                out.append(f"{path}/{k}: not in frozen (live={a[k]!r})")
            else:
                out.extend(_diff(a[k], b[k], f"{path}/{k}"))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(_diff(x, y, f"{path}[{i}]"))
        return out
    return [] if a == b else [f"{path}: live={a!r} frozen={b!r}"]


def compare_to_frozen(live: Dict, frozen: Dict) -> List[str]:
    """Return a list of differences; empty means the frozen numbers hold.
    If the live export skipped the structural checks (run_checks=False), they
    are left out of the comparison rather than reported as a difference."""
    a, b = comparable(live), comparable(frozen)
    if a["overall"].get("structural_checks") is None:
        a["overall"] = {k: v for k, v in a["overall"].items() if k != "structural_checks"}
        b["overall"] = {k: v for k, v in b["overall"].items() if k != "structural_checks"}
    return _diff(a, b)


def load_frozen() -> Dict:
    return json.loads(config.FROZEN_STATS.read_text(encoding="utf-8"))


def assert_frozen(run_checks: bool = True) -> List[str]:
    """Compute live stats and compare. Raises AssertionError on any difference."""
    diffs = compare_to_frozen(compute_stats(run_checks=run_checks), load_frozen())
    if diffs:
        raise AssertionError("graph no longer matches graph_stats_frozen.json:\n  "
                             + "\n  ".join(diffs))
    return diffs
