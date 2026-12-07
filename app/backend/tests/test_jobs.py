"""
Upload jobs, models and the new endpoints (TRACK_A_UI_FINAL.md run 1, Phase 3).

    app/backend/venv/bin/python -m app.backend.tests.test_jobs

No LLM call, no diarization, no graph write: the naming call, the diarizer,
the extractor (MockLLMExtractor), the embedder and the graph writer are all
fakes, and jobs and meeting folders go to a temp directory. Reads the live
graph (read-only) for the meeting list and /ask scope.
"""
import io
import json
import tempfile
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from .. import ask as ask_mod, config, ingest, jobs, main, meetings
from ._harness import check, raises, run

TMP = Path(tempfile.mkdtemp(prefix="track_a_jobs_"))
config.MEETINGS_DIR = TMP / "meetings"
config.ASK_FEEDBACK = TMP / "ask_feedback.jsonl"
SRT = (config.TRANSCRIPTS_DIR / "meeting_001.srt").read_bytes()
BROKEN = (config.REPO / "demo" / "broken_transcript.txt").read_bytes()
MAP_001 = json.loads(config.SPEAKER_MAPS.read_text(encoding="utf-8"))["maps"]["meeting_001"]
ATTENDEES = sorted(set(MAP_001.values()))
FROZEN_FILES = [config.ROSTERS, config.MEETING_DATES, config.SPEAKER_MAPS, config.COVERAGE, config.ADHERENCE]


class Fakes:
    def __init__(self, existing=None, extractor_gate=None):
        self.calls = {"diarize": 0, "propose": 0, "extractor": 0, "write": 0, "embed": 0}
        self.existing = list(existing or config.FROZEN_MEETINGS)
        self.written = None
        self.gate = extractor_gate

    def deps(self):
        from extractors.llm_extractor import MockLLMExtractor
        f = self

        def diarize(audio, work):
            f.calls["diarize"] += 1
            out = Path(work) / "diarized.srt"
            out.write_bytes(SRT)
            return out

        def propose(transcript, attendees):
            f.calls["propose"] += 1
            sources = {k: "model" for k in MAP_001}
            sources["SPEAKER_3"] = "elimination"
            warnings = [{"label": "SPEAKER_3", "name": MAP_001["SPEAKER_3"], "kind": "named_by_elimination",
                         "message": "named by elimination", "evidence": []}]
            return dict(MAP_001), sources, warnings

        class GatedMock(MockLLMExtractor):
            def extract_meeting(self, windows, meeting_date="", on_window=None):
                if f.gate is not None:
                    f.gate["started"].set()
                    f.gate["go"].wait(10)
                return super().extract_meeting(windows, meeting_date, on_window)

        def make_extractor(model):
            f.calls["extractor"] += 1
            return GatedMock()

        def embed(texts):
            f.calls["embed"] += 1
            return [[0.0] * 384 for _ in texts]

        def write(meeting_id, date, triples, rows, triple_chunks, replace):
            f.calls["write"] += 1
            f.written = dict(meeting_id=meeting_id, date=date, triples=triples, rows=rows,
                             triple_chunks=triple_chunks, replace=replace)
            return {"relations": len(triples), "chunks": len(rows)}

        def models():
            return [{"id": "gemini-2.5-flash-lite", "label": "Flash-Lite", "available": True, "unavailable_reason": None},
                    {"id": "llama3.1:8b", "label": "Llama", "available": False,
                     "unavailable_reason": "the local Ollama server is not running"}]

        return jobs.Deps(diarize=diarize, propose=propose, make_extractor=make_extractor,
                         existing_meetings=lambda: list(f.existing), existing_entities=lambda: [("Jayashree", "PERSON")],
                         embed=embed, embed_model="fake-minilm", write=write, models=models)


def _client(fakes):
    jobs._runner = jobs.Runner(deps=fakes.deps(), jobs_dir=TMP / "jobs" / str(time.time_ns()))
    return TestClient(main.app)


def _upload(c, meeting_id="test_meeting_a", data=SRT, name="m.srt", kind="transcript", replace=False,
            attendees=None, model="gemini-2.5-flash-lite", date="2026-03-02"):
    return c.post("/meetings", files={"file": (name, io.BytesIO(data), "application/octet-stream")},
                  data={"meeting_id": meeting_id, "kind": kind, "model": model, "date": date,
                        "attendees": ",".join(attendees or ATTENDEES), "replace": str(replace).lower()})


def _wait(c, job_id, statuses, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/jobs/{job_id}").json()
        if j["status"] in statuses:
            return j
        time.sleep(0.05)
    return c.get(f"/jobs/{job_id}").json()


def _hashes():
    import hashlib
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in FROZEN_FILES}


def test_full_transcript_job():
    before = _hashes()
    f = Fakes()
    c = _client(f)
    r = _upload(c)
    check("upload: 202 with a job id", r.status_code == 202 and r.json().get("job_id"), r.text[:200])
    jid = r.json()["job_id"]
    j = _wait(c, jid, ("waiting", "failed"))
    check("pauses at confirm_speakers", j["status"] == "waiting" and j["current_stage"] == "confirm_speakers", j["status"])
    st = j["stages"]
    check("diarize skipped for a transcript", st["diarize"]["status"] == "skipped")
    check("parse done with a turn count", st["parse"]["status"] == "done" and st["parse"]["counter"]["done"] > 50)
    check("no extraction before confirmation", f.calls["extractor"] == 0 and f.calls["write"] == 0)
    cards = j["speakers"]
    check("one card per voice (4)", [x["label"] for x in cards] == sorted(MAP_001), str([x["label"] for x in cards]))
    check("each card: turns, two sample lines with timestamps",
          all(x["turns"] > 0 and len(x["samples"]) == 2 and x["samples"][0]["timestamp"] for x in cards))
    check("proposals come from the attendee list", all(x["proposed"] in ATTENDEES for x in cards))
    s3 = next(x for x in cards if x["label"] == "SPEAKER_3")
    check("source and warning shown for the elimination voice",
          s3["source"] == "elimination" and s3["warnings"] and s3["warnings"][0]["kind"] == "named_by_elimination")
    check("/jobs/current returns the waiting job", c.get("/jobs/current").json()["job"]["job_id"] == jid)
    busy = _upload(c, meeting_id="test_meeting_b")
    check("a second upload while one waits: 409 busy", busy.status_code == 409 and busy.json()["detail"]["code"] == "busy")

    r = c.post(f"/jobs/{jid}/speakers", json={"mapping": dict(MAP_001)})
    check("confirm: 200", r.status_code == 200, r.text[:200])
    j = _wait(c, jid, ("done", "failed"))
    check("job done", j["status"] == "done", json.dumps(j.get("error"))[:300])
    st = j["stages"]
    check("every stage done or skipped", all(st[s]["status"] in ("done", "skipped") for s in jobs.STAGES),
          str({s: st[s]["status"] for s in jobs.STAGES}))
    check("extract counter reached n of n", st["extract"]["counter"]["done"] == st["extract"]["counter"]["total"] > 0,
          str(st["extract"]["counter"]))
    check("each stage has elapsed time", all(st[s]["elapsed_s"] is not None for s in jobs.STAGES if s != "diarize"))
    w = f.written
    check("writer called once with triples and chunks", f.calls["write"] == 1 and w["triples"] and w["rows"])
    check("every triple has its chunk", all(cids for cids in w["triple_chunks"]), str(w["triple_chunks"][:3]))
    check("triples carry confirmed names, not labels",
          not any(t.subject.startswith("SPEAKER") or t.object.startswith("SPEAKER") for t in w["triples"]))
    check("chunk rows have 384-dim vectors and the meeting id",
          all(len(x["embedding"]) == 384 and x["meeting_id"] == "test_meeting_a" for x in w["rows"]))
    d = config.MEETINGS_DIR / "measured" / "test_meeting_a"
    man = json.loads((d / "meeting.json").read_text(encoding="utf-8"))
    check("folder: meeting.json with date, model, attendees",
          (man["date"], man["model"], man["attendees"]) == ("2026-03-02", "gemini-2.5-flash-lite", ATTENDEES))
    check("folder: transcript, speaker map, triples, aliases",
          all((d / n).exists() for n in ("transcript.srt", "speaker_map.json", "triples.json", "aliases.json")))
    check("folder files read back through the registry",
          meetings.source("test_meeting_a") == "folder" and len(meetings.triples("test_meeting_a")) == len(w["triples"])
          and meetings.triples("test_meeting_a")[0].triple_id.startswith("test_meeting_a:n"))
    check("chunks read back match the written chunk ids",
          [x.chunk_id for x in meetings.chunks("test_meeting_a")] == [x["chunk_id"] for x in w["rows"]])
    check("nothing the frozen numbers come from changed", _hashes() == before)


def test_parse_failure_stops_before_any_llm_call():
    f = Fakes()
    c = _client(f)
    jid = _upload(c, meeting_id="broken_one", data=BROKEN, name="broken_transcript.txt").json()["job_id"]
    j = _wait(c, jid, ("failed", "done", "waiting"))
    check("broken transcript: job failed", j["status"] == "failed", j["status"])
    check("failed at parse", j["stages"]["parse"]["status"] == "failed" and j["error"]["stage"] == "parse")
    check("the ParseError message is kept", "parse" in j["error"] and j["error"]["message"], json.dumps(j["error"])[:200])
    check("no naming call, no extractor, no write", f.calls["propose"] == f.calls["extractor"] == f.calls["write"] == 0,
          str(f.calls))
    check("later stages not run", all(j["stages"][s]["status"] == "not_run" for s in ("confirm_speakers", "extract", "write")))
    check("nothing_written flag", j["nothing_written"] is True)
    check("no folder for the failed meeting", not (config.MEETINGS_DIR / "measured" / "broken_one").exists())


def test_rejected_mappings():
    f = Fakes()
    c = _client(f)
    jid = _upload(c, meeting_id="map_test").json()["job_id"]
    _wait(c, jid, ("waiting",))
    twice = dict(MAP_001)
    twice["SPEAKER_1"] = twice["SPEAKER_0"]
    r = c.post(f"/jobs/{jid}/speakers", json={"mapping": twice})
    check("one attendee twice: 400 attendee_twice", r.status_code == 400 and r.json()["detail"]["code"] == "attendee_twice",
          r.text[:200])
    r = c.post(f"/jobs/{jid}/speakers", json={"mapping": {"SPEAKER_0": ATTENDEES[0]}})
    check("a voice left out: 400", r.status_code == 400)
    bad = dict(MAP_001)
    bad["SPEAKER_0"] = "Bob"
    check("a name not on the attendee list: 400", c.post(f"/jobs/{jid}/speakers", json={"mapping": bad}).status_code == 400)
    check("still waiting after rejections", c.get(f"/jobs/{jid}").json()["status"] == "waiting")
    ok = dict(MAP_001)
    ok["SPEAKER_2"] = jobs.NOT_ATTENDEE
    check("'not an attendee' is accepted", c.post(f"/jobs/{jid}/speakers", json={"mapping": ok}).status_code == 200)
    j = _wait(c, jid, ("done", "failed"))
    check("job finishes", j["status"] == "done", json.dumps(j.get("error"))[:200])
    check("the unmapped voice's triples are dropped (no SPEAKER_2 entity)",
          not any("SPEAKER" in (t.subject + t.object) for t in f.written["triples"]))


def test_cancel_while_waiting():
    f = Fakes()
    c = _client(f)
    jid = _upload(c, meeting_id="cancel_wait").json()["job_id"]
    _wait(c, jid, ("waiting",))
    r = c.post(f"/jobs/{jid}/cancel")
    check("cancel: 200", r.status_code == 200, r.text[:200])
    j = _wait(c, jid, ("cancelled", "failed", "done"))
    check("cancelled", j["status"] == "cancelled" and j["stages"]["confirm_speakers"]["status"] == "cancelled",
          j["status"])
    check("nothing extracted or written", f.calls["extractor"] == 0 and f.calls["write"] == 0)
    check("cancelling again: 409", c.post(f"/jobs/{jid}/cancel").status_code == 409)
    check("/jobs/current still shows a job that just ended", (c.get("/jobs/current").json()["job"] or {}).get("job_id") == jid)
    jobs._runner.get(jid).graph = "demo copy" if config.GRAPH_NAME != "demo copy" else "measured"
    check("/jobs/current hides a job run on the other graph", c.get("/jobs/current").json()["job"] is None)
    check("/meetings lists no job run on the other graph",
          jid not in [x["job_id"] for x in c.get("/meetings").json()["jobs"]])
    jobs._runner.get(jid).graph = config.GRAPH_NAME
    jobs._runner.get(jid).finished_at -= 3600
    check("/jobs/current hides a job that ended over 30 minutes ago", c.get("/jobs/current").json()["job"] is None)
    r = _upload(c, meeting_id="after_cancel")
    check("a new upload is accepted after cancel", r.status_code == 202, r.text[:200])
    c.post(f"/jobs/{r.json()['job_id']}/cancel")
    _wait(c, r.json()["job_id"], ("cancelled",))


def test_cancel_during_extraction():
    gate = {"started": threading.Event(), "go": threading.Event()}
    f = Fakes(extractor_gate=gate)
    c = _client(f)
    jid = _upload(c, meeting_id="cancel_extract").json()["job_id"]
    _wait(c, jid, ("waiting",))
    c.post(f"/jobs/{jid}/speakers", json={"mapping": dict(MAP_001)})
    check("extraction started", gate["started"].wait(10))
    check("cancel during extraction: 200", c.post(f"/jobs/{jid}/cancel").status_code == 200)
    gate["go"].set()
    j = _wait(c, jid, ("cancelled", "failed", "done"))
    check("stops between windows: cancelled at extract",
          j["status"] == "cancelled" and j["stages"]["extract"]["status"] == "cancelled", j["status"])
    check("nothing written", f.calls["write"] == 0)


def test_replace_guard_and_validation():
    f = Fakes(existing=list(config.FROZEN_MEETINGS) + ["meeting_009"])
    c = _client(f)
    for m in config.FROZEN_MEETINGS:
        r = _upload(c, meeting_id=m, replace=True)
        check(f"{m} with replace on the measured graph: 409 frozen_meeting",
              r.status_code == 409 and r.json()["detail"]["code"] == "frozen_meeting", r.text[:150])
    r = _upload(c, meeting_id="meeting_009")
    check("an existing meeting without replace: 409 exists", r.status_code == 409 and r.json()["detail"]["code"] == "exists")
    check("bad meeting name: 400", _upload(c, meeting_id="Bad Name!").status_code == 400)
    check("transcript with an audio extension: 400", _upload(c, meeting_id="x1", name="m.mp3").status_code == 400)
    check("audio with a text extension: 400", _upload(c, meeting_id="x2", kind="audio").status_code == 400)
    check("no attendees: 400", _upload(c, meeting_id="x3", attendees=[" "]).status_code == 400)
    check("attendee listed twice: 400", _upload(c, meeting_id="x4", attendees=["A", "a"]).status_code == 400)
    check("bad date: 400", _upload(c, meeting_id="x5", date="5 Jan").status_code == 400)
    r = _upload(c, meeting_id="x6", model="llama3.1:8b")
    check("an unavailable model: 400 with the reason", r.status_code == 400 and "Ollama" in r.text, r.text[:150])
    check("an unknown model: 400", _upload(c, meeting_id="x7", model="gpt-9").status_code == 400)
    check("none of these started a job", f.calls == {"diarize": 0, "propose": 0, "extractor": 0, "write": 0, "embed": 0})
    r = _upload(c, meeting_id="meeting_009", replace=True)
    check("an existing non-frozen meeting with replace: accepted", r.status_code == 202, r.text[:150])
    j = _wait(c, r.json()["job_id"], ("waiting",))
    c.post(f"/jobs/{j['job_id']}/cancel")
    _wait(c, j["job_id"], ("cancelled",))


def test_audio_job_uses_the_diarizer():
    f = Fakes()
    c = _client(f)
    jid = _upload(c, meeting_id="audio_one", kind="audio", name="talk.mp3", data=b"ID3fakeaudio").json()["job_id"]
    j = _wait(c, jid, ("waiting", "failed"))
    check("audio: diarize stage ran (fake diarizer)", f.calls["diarize"] == 1 and j["stages"]["diarize"]["status"] == "done",
          j["stages"]["diarize"]["status"])
    check("audio: then parse and the speaker pause", j["status"] == "waiting")
    c.post(f"/jobs/{jid}/cancel")
    _wait(c, jid, ("cancelled",))


def test_restart_marks_active_jobs_failed():
    f = Fakes()
    d = TMP / "jobs" / "restart"
    r1 = jobs.Runner(deps=f.deps(), jobs_dir=d)
    job = r1.submit(meeting_id="restart_one", kind="transcript", filename="m.srt", data=SRT,
                    model="gemini-2.5-flash-lite", date="", attendees=ATTENDEES, replace=False)
    t0 = time.time()
    while job.status != "waiting" and time.time() - t0 < 10:
        time.sleep(0.05)
    r2 = jobs.Runner(deps=f.deps(), jobs_dir=d)
    j = r2.get(job.job_id)
    check("a job active when the backend stopped is reloaded as failed",
          j is not None and j.status == "failed" and "restarted" in j.error["message"])
    r1.cancel(job.job_id)


def test_models_health_options():
    c = TestClient(main.app)
    ms = c.get("/models").json()["models"]
    ids = [m["id"] for m in ms]
    check("models: Flash-Lite (default), 3.8 Flash, Llama", ids == ["gemini-2.5-flash-lite", "gemini-3.8-flash", "llama3.1:8b"])
    check("models: Flash-Lite is the default", [m["id"] for m in ms if m["default"]] == ["gemini-2.5-flash-lite"])
    llama = ms[2]
    check("models: Llama marked local, slow; available only if Ollama answers",
          llama["note"] == "local, slow" and llama["available"] == ingest.ollama_up())
    h = c.get("/health").json()
    check("health: names the live graph", h.get("graph_name") == config.GRAPH_NAME == "measured", str(h))
    o = c.get("/labels/options").json()
    check("labels/options: demo_mode flag and file name", isinstance(o.get("demo_mode"), bool) and o.get("labels_file"))
    m = c.get("/meetings").json()
    check("meetings: graph name, measured line, discussed share, jobs list",
          m["graph_name"] == "measured" and "362 entities" in m["measured"]["text"]
          and m["summary"]["discussed"] == 147 and isinstance(m["jobs"], list))
    check("meetings: each row has a model and a status",
          all(r["model"] and r["status"] == "In graph" for r in m["meetings"]))


def test_flash_request_body():
    """The Flash option sends the labeller's thinking config; the default model's request is unchanged."""
    import urllib.request
    from extractors.llm_extractor import LLMExtractor
    seen = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"choices": [{"message": {"content": '{"triples": []}'}}]}).encode()

    real = urllib.request.urlopen
    urllib.request.urlopen = lambda req, **kw: (seen.append(json.loads(req.data)), Resp())[1]
    try:
        LLMExtractor(model="gemini-2.5-flash-lite", api_key="x")._call_api("s", "u")
        ingest.make_extractor("gemini-3.8-flash")._call_api("s", "u")
    finally:
        urllib.request.urlopen = real
    default, flash = seen
    check("default model: max_tokens 2000, no extra fields", default["max_tokens"] == 2000 and "extra_body" not in default)
    check("Flash: thinking_level low, as the labeller sends it",
          flash["extra_body"] == {"google": {"thinking_config": {"thinking_level": "low"}}} and flash["model"] == "gemini-3.8-flash")
    check("Flash: more max_tokens (thinking counts against it)", flash["max_tokens"] == 4000)
    check("both constrained to the triple schema", "response_format" in default and "response_format" in flash)


def test_ask_modes_and_feedback():
    from query import QueryRun
    calls = {"cypher": 0, "retrieve": 0, "topic": 0}

    def run_query(q):
        calls["cypher"] += 1
        return QueryRun(cypher="MATCH (n) RETURN n LIMIT 0", rows=[], attempts=[])

    def rank(q, ms):
        calls["retrieve"] += 1
        return {m: [] for m in ms}

    def topic(q):
        calls["topic"] += 1
        return "meetings"

    fake = ask_mod.AskDeps(run_query=run_query, rank=rank, llm=lambda s, u: '{"meetings": []}', topic=topic, floor=0.3)
    real = ask_mod.default_deps
    ask_mod.default_deps = lambda: fake
    c = TestClient(main.app)
    try:
        for mode, cy, rt, route in [("graph", 1, 0, "graph_only"), ("transcript", 0, 1, "transcript_only"),
                                    ("cypher", 1, 0, "graph_only"), ("retrieval", 0, 1, "transcript_only")]:
            calls.update(cypher=0, retrieve=0, topic=0)
            r = c.post("/ask", json={"question": "who owns the GPU purchase?", "mode": mode}).json()
            check(f"/ask mode {mode}: ran {'Cypher only' if cy else 'retrieval only'}, route {route}",
                  (calls["cypher"], calls["retrieve"], calls["topic"], r["route"], r["mode_requested"])
                  == (cy, rt, 0, route, mode), f"{calls} {r.get('route')}")
        calls.update(cypher=0, retrieve=0, topic=0)
        r = c.post("/ask", json={"question": "who owns the GPU purchase?"}).json()
        check("/ask default is auto (topic check, Cypher and retrieval together; nothing found -> mode none)",
              r["mode_requested"] == "auto" and calls == {"cypher": 1, "retrieve": 1, "topic": 1}
              and (r["route"], r["mode"]) == ("union", "none") and r["message"].startswith("No answer in these meetings"),
              f"{calls} {r.get('route')} {r.get('mode')}")
        check("/ask scope: every meeting in the live graph", r["meetings_in_scope"] == meetings.meeting_ids())
        check("/ask bad mode: 422", c.post("/ask", json={"question": "x y z", "mode": "both"}).status_code == 422)
    finally:
        ask_mod.default_deps = real
    r = c.post("/ask/feedback", json={"question": "who owns the GPU purchase?", "useful": True, "mode": "retrieval"})
    rows = [json.loads(x) for x in config.ASK_FEEDBACK.read_text(encoding="utf-8").splitlines()]
    check("feedback: 201, appended to its own file", r.status_code == 201 and rows[-1]["useful"] is True
          and config.ASK_FEEDBACK.name == "ask_feedback.jsonl")


def test_triple_statement_shared():
    import inspect
    from graph.neo4j_graph import KnowledgeGraph
    from utils.models import Triple
    src = inspect.getsource(KnowledgeGraph.insert_triples)
    check("insert_triples (CLI) builds each statement with triple_statement", "self.triple_statement(" in src)
    t = Triple(subject="Pavan", subject_type="PERSON", relation="assigned_to", object="GPU order",
               object_type="TASK", confidence=0.9, source_meeting="m", timestamp=12.5, deadline_date="2026-03-01")
    cy, params = KnowledgeGraph().triple_statement(t, "m", "2026-03-01", "now")
    check("statement: MERGE entities, CREATE the edge, second type label",
          "MERGE (s:Entity" in cy and "CREATE (s)-[r:RELATION" in cy and "s:PERSON" in cy)
    check("statement params", params["meeting_id"] == "m" and params["utterance_time"] == 12.5
          and params["deadline_date"] == "2026-03-01")
    from .. import ingest as ing
    check("the job writer uses the same statement", "triple_statement" in inspect.getsource(ing.write_meeting))


if __name__ == "__main__":
    run([test_full_transcript_job, test_parse_failure_stops_before_any_llm_call, test_rejected_mappings,
         test_cancel_while_waiting, test_cancel_during_extraction, test_replace_guard_and_validation,
         test_audio_job_uses_the_diarizer, test_restart_marks_active_jobs_failed, test_models_health_options,
         test_flash_request_body, test_ask_modes_and_feedback, test_triple_statement_shared])
