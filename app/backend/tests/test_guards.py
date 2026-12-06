"""
Guards from TRACK_A_UI_FINAL.md run 1, Phase 2 (backend side). Needs the live
graph, read-only. No Gemini call, no write.

    app/backend/venv/bin/python -m app.backend.tests.test_guards

  - item 1: the frozen stats (13 queries and report_graph.py) count only the
    5 frozen meetings, so a sixth meeting cannot move them
  - the Neo4j password never goes on a command line
  - item 6: a config value names the live graph; replacing a frozen meeting
    is refused on the measured graph
  - item 2: new and reprocessed meetings get their own folder, never output/
"""
import importlib.util
import os
import subprocess
import sys

from .. import config, guards, stats
from ._harness import check, raises, run

FROZEN = list(config.FROZEN_MEETINGS)
FOUR = [m for m in FROZEN if m != "meeting_005"]
UNSCOPED = {"version", "other_labels", "other_rel_types"}
# docs/track_a_finish_plan.md section 3: the 8 relation and 5 entity queries.
REL_QUERIES = {"relations", "rel_by_meeting", "rel_type_overall", "rel_type_by_meeting",
               "entities_by_meeting", "multi_meeting_entities", "meeting_dates", "ingested_at_range"}
ENT_QUERIES = {"entities", "new_entities_by_meeting", "entity_type", "speaker_placeholders", "isolated_entities"}


def test_every_paper_query_is_scoped():
    check("the query table is exactly the 16 known queries",
          set(stats.QUERIES) == UNSCOPED | REL_QUERIES | ENT_QUERIES, str(sorted(stats.QUERIES)))
    for k, q in stats.QUERIES.items():
        if k in UNSCOPED:
            check(f"{k}: left unscoped (not a paper number)", "$f" not in q)
        elif k in REL_QUERIES:
            check(f"{k}: filtered to r.source_meeting IN $f", "r.source_meeting IN $f" in q, q)
        else:
            check(f"{k}: filtered to e.first_meeting IN $f", "e.first_meeting IN $f" in q, q)


def test_scoping_filters_the_live_graph():
    """Drop meeting_005 from $f: the counts must fall by exactly its share.
    This is the mechanism a sixth meeting relies on, shown on real data."""
    full = stats.compute_stats(run_checks=False)
    part = stats.compute_stats(run_checks=False, meetings=FOUR)
    m5 = full["by_meeting"]["meeting_005"]
    check("full scope: 362 entities, 469 relations",
          (full["overall"]["entities"], full["overall"]["relations"]) == (362, 469))
    check("without 005: relations fall by 005's 90",
          part["overall"]["relations"] == 469 - m5["relations"] == 379, str(part["overall"]["relations"]))
    check("without 005: entities fall by those first seen in 005",
          part["overall"]["entities"] == 362 - m5["entities_first_seen"], str(part["overall"]["entities"]))
    check("without 005: by_meeting has the other four only", sorted(part["by_meeting"]) == FOUR)
    check("without 005: the other meetings' numbers are untouched",
          all(part["by_meeting"][m] == full["by_meeting"][m] for m in FOUR))


def _report_graph():
    spec = importlib.util.spec_from_file_location("report_graph", config.REPO / "benchmarks" / "report_graph.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_graph_is_scoped():
    rg = _report_graph()
    check("report_graph: MEETINGS are the 5 frozen meetings", rg.MEETINGS == FROZEN)
    allr = rg.load_neo4j(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD)
    four = rg.load_neo4j(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD, meetings=FOUR)
    check("report_graph: 469 edges for the 5 meetings", len(allr) == 469, str(len(allr)))
    check("report_graph: 379 without meeting_005", len(four) == 379, str(len(four)))
    check("report_graph: the roster check reads only the 5 meetings' rosters",
          "for m in MEETINGS for n in rosters.get(m, [])" in (config.REPO / "benchmarks/report_graph.py").read_text(encoding="utf-8"))


def test_password_not_on_the_command_line():
    seen = {}
    real = stats.subprocess.run

    def fake_run(argv, **kw):
        seen["argv"], seen["env"] = list(argv), kw.get("env") or {}
        return subprocess.CompletedProcess(argv, 0, stdout="  PASS  x  (y)\n1 passed, 0 failed\n", stderr="")
    stats.subprocess.run = fake_run
    try:
        stats._structural_checks()
    finally:
        stats.subprocess.run = real
    check("structural checks: no password in the argv",
          config.NEO4J_PASSWORD not in " ".join(seen["argv"]) and "--neo4j-password" not in seen["argv"], str(seen["argv"]))
    check("structural checks: password and URI passed in the environment",
          seen["env"].get("NEO4J_PASSWORD") == config.NEO4J_PASSWORD and seen["env"].get("NEO4J_URI") == config.NEO4J_URI)
    src = (config.REPO / "app/backend/stats.py").read_text(encoding="utf-8")
    check("stats.py source passes no --neo4j-password", "--neo4j-password" not in src)


def _config_in_subprocess(env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ("TRACK_A_GRAPH", "NEO4J_URI")}
    env.update(env_extra)
    r = subprocess.run([sys.executable, "-c",
                        "from app.backend import config as c; print(c.GRAPH_NAME, c.NEO4J_URI, c.is_measured_graph())"],
                       cwd=config.REPO, capture_output=True, text=True, env=env)
    return r.stdout.strip()


def test_graph_name_config():
    check("default graph is 'measured' on bolt 7687",
          _config_in_subprocess({}) == "measured bolt://localhost:7687 True", _config_in_subprocess({}))
    out = _config_in_subprocess({"TRACK_A_GRAPH": "demo"})
    check("TRACK_A_GRAPH=demo gives 'demo copy' on bolt 7688", out == "demo copy bolt://localhost:7688 False", out)
    out = _config_in_subprocess({"TRACK_A_GRAPH": "demo", "NEO4J_URI": "bolt://localhost:7687"})
    check("'demo copy' pointed at 7687 still counts as measured", out.endswith("True"), out)
    check("is_measured_graph: name measured on 7688", config.is_measured_graph("bolt://localhost:7688", "measured"))
    check("is_measured_graph: demo copy on 7688 is not", not config.is_measured_graph("bolt://localhost:7688", "demo copy"))


def test_replace_guard():
    e = raises("frozen id refused on the measured graph even with replace",
               lambda: guards.check_meeting_write("meeting_003", True, FROZEN), guards.WriteRefused)
    check("refusal code frozen_meeting", e is not None and e.code == "frozen_meeting")
    for m in FROZEN:
        raises(f"{m} refused on measured", lambda: guards.check_meeting_write(m, True, FROZEN), guards.WriteRefused)
    demo = dict(uri="bolt://localhost:7688", name="demo copy")
    guards.check_meeting_write("meeting_003", True, FROZEN, **demo)
    check("frozen id with replace allowed on the demo copy", True)
    e = raises("frozen id without replace refused on the demo copy (exists)",
               lambda: guards.check_meeting_write("meeting_003", False, FROZEN, **demo), guards.WriteRefused)
    check("refusal code exists", e is not None and e.code == "exists")
    raises("'demo copy' name on the measured port is still refused",
           lambda: guards.check_meeting_write("meeting_003", True, FROZEN, uri="bolt://localhost:7687", name="demo copy"),
           guards.WriteRefused)
    guards.check_meeting_write("meeting_006", False, FROZEN)
    check("a new id is allowed on the measured graph", True)
    for bad in ["Meeting 6", "../output", "", "a" * 65, "meeting_006/../../x"]:
        raises(f"bad id {bad[:20]!r} refused", lambda: guards.check_meeting_write(bad, False, []), guards.WriteRefused)


def test_output_paths():
    d = guards.meeting_dir("meeting_006")
    check("meeting_dir under results/track_a/meetings/", d == (config.MEETINGS_DIR / "meeting_006").resolve(), str(d))
    check("meeting_dir does not create anything", not d.exists() or d.is_dir())
    for p in [config.REPO / "output", config.REPO / "output" / "coverage.json",
              config.REPO / "output" / "adherence_constrained.json", config.ROSTERS, config.MEETING_DATES,
              config.SPEAKER_MAPS, config.TRANSCRIPTS_DIR / "meeting_006.srt", config.FROZEN_STATS]:
        raises(f"refused: {p.relative_to(config.REPO)}", lambda: guards.check_output_path(p), guards.WriteRefused)


if __name__ == "__main__":
    run([test_every_paper_query_is_scoped, test_scoping_filters_the_live_graph, test_report_graph_is_scoped,
         test_password_not_on_the_command_line, test_graph_name_config, test_replace_guard, test_output_paths])
