"""
Track A backend (TRACK_A_UI_SPEC.md §2). Run from capstone_pipeline:

    app/backend/venv/bin/python -m uvicorn app.backend.main:app --port 8000

Run 1 of TRACK_A_UI_FINAL.md added the upload and jobs path (POST /meetings,
/jobs), the live graph's name on /health, /ask modes and Ask feedback.
"""
import json
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from neo4j.exceptions import AuthError, ServiceUnavailable, SessionExpired
from pydantic import BaseModel, Field

from utils.env import load_env

load_env()   # Gemini key etc. from capstone_pipeline/.env, same as the CLI

from . import ask as ask_mod  # noqa: E402
from . import config, ingest, jobs, labels, meetings as meetings_mod, read_api  # noqa: E402

app = FastAPI(title="Meeting KG backend", version="0.1")


@app.on_event("startup")
def _warm_up_embeddings():
    """Load MiniLM in the background at startup (run 3): the first question
    otherwise pays the model load (about 8 s) inside its retrieval stage."""
    import threading

    def warm():
        import sys
        import time
        t = time.time()
        try:
            from . import embeddings
            embeddings.embed(["warm up"])
            print(f"[warm-up] MiniLM loaded in {time.time() - t:.1f} s", file=sys.stderr, flush=True)
        except Exception as e:           # retrieval loads it on first use instead
            print(f"[warm-up] MiniLM not loaded: {type(e).__name__}", file=sys.stderr, flush=True)
    threading.Thread(target=warm, name="embed-warmup", daemon=True).start()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
)


@app.exception_handler(ServiceUnavailable)
@app.exception_handler(SessionExpired)
@app.exception_handler(AuthError)
async def neo4j_down(request: Request, exc: Exception):
    return JSONResponse(status_code=503, content={"detail": "neo4j_unreachable", "error": str(exc)[:300]})


def _check_meetings(ids: Optional[List[str]]) -> Optional[List[str]]:
    if not ids:
        return None
    bad = [m for m in ids if m not in meetings_mod.meeting_ids()]
    if bad:
        raise HTTPException(400, f"unknown meeting(s): {bad}")
    return ids


def _split(v: Optional[str]) -> Optional[List[str]]:
    return [x for x in v.split(",") if x] if v else None


# ------------------------------------------------------------------- read

@app.get("/health")
def health():
    return read_api.health()


@app.get("/meetings")
def meetings_list():
    out = read_api.meeting_list()
    out["jobs"] = [j.to_dict() for j in jobs.runner().recent(5, config.GRAPH_NAME)]
    return out


@app.get("/meetings/{meeting_id}/audio")
def meeting_audio(meeting_id: str):
    if meeting_id not in meetings_mod.meeting_ids():
        raise HTTPException(404, f"unknown meeting {meeting_id}")
    p = read_api.audio_path(meeting_id)
    if p is None:
        raise HTTPException(404, f"no audio for {meeting_id} on this machine")
    return FileResponse(p)


# ------------------------------------------------------------- upload, jobs

@app.get("/models")
def models():
    return {"models": ingest.models()}


def _job_call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except jobs.JobError as e:
        raise HTTPException(e.status, {"message": e.message, "code": e.code})


def _attendees(raw: str) -> List[str]:
    raw = (raw or "").strip()
    if raw.startswith("["):
        try:
            return [str(x) for x in json.loads(raw)]
        except json.JSONDecodeError:
            raise HTTPException(400, "attendees must be a JSON list or comma-separated names")
    return [x for x in raw.split(",")]


@app.post("/meetings", status_code=202)
async def meeting_upload(file: UploadFile = File(...), meeting_id: str = Form(...),
                         kind: Literal["audio", "transcript"] = Form("transcript"),
                         model: str = Form(config.LLM_MODEL), date: str = Form(""),
                         attendees: str = Form(""), replace: bool = Form(False)):
    data = await file.read(config.UPLOAD_MAX_BYTES + 1)
    job = _job_call(jobs.runner().submit, meeting_id=meeting_id.strip(), kind=kind, filename=file.filename or "",
                    data=data, model=model, date=date.strip(), attendees=_attendees(attendees), replace=replace)
    return job.to_dict()


JOB_SHOWN_AFTER_END_S = 30 * 60


@app.get("/jobs/current")
def job_current():
    """The active job, else one on this graph that ended in the last 30 minutes, else
    none: an old failed test job, or a job run on the other graph, must not sit in
    the tracker during a demo."""
    import time
    r = jobs.runner()
    j = r.active()
    if j is None:
        last = next(iter(r.recent(1, config.GRAPH_NAME)), None)
        if last is not None and last.finished_at and time.time() - last.finished_at < JOB_SHOWN_AFTER_END_S:
            j = last
    return {"job": j.to_dict() if j else None}


@app.get("/jobs/{job_id}")
def job_get(job_id: str):
    j = jobs.runner().get(job_id)
    if j is None:
        raise HTTPException(404, f"unknown job {job_id}")
    return j.to_dict()


class SpeakersRequest(BaseModel):
    mapping: Dict[str, str]          # voice label -> attendee name, or "__not_attendee__"


@app.post("/jobs/{job_id}/speakers")
def job_speakers(job_id: str, req: SpeakersRequest):
    return _job_call(jobs.runner().confirm, job_id, req.mapping).to_dict()


@app.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    return _job_call(jobs.runner().cancel, job_id).to_dict()


@app.get("/meetings/{meeting_id}")
def meeting(meeting_id: str):
    sample = labels.load_sample()
    sample_ids = {t["triple_id"] for t in sample["triples"]} if sample else set()
    d = read_api.meeting_detail(meeting_id, sample_ids, labels.labelled_sample_ids(),
                                labels.latest_by_triple())
    if d is None:
        raise HTTPException(404, f"unknown meeting {meeting_id}")
    return d


@app.get("/chunks/{chunk_id}")
def chunk(chunk_id: str):
    d = read_api.chunk_detail(chunk_id)
    if d is None:
        raise HTTPException(404, f"unknown chunk {chunk_id}")
    return d


@app.get("/graph")
def graph(meetings: Optional[str] = Query(None, description="comma-separated meeting ids"),
          types: Optional[str] = Query(None, description="comma-separated entity types (e.type)"),
          hide_discussed: bool = True,
          limit: int = Query(config.MAX_GRAPH_NODES, ge=1, le=config.MAX_GRAPH_NODES)):
    return read_api.graph(_check_meetings(_split(meetings)), _split(types), hide_discussed, limit)


@app.get("/entities/{name:path}")
def entity(name: str):
    d = read_api.entity(name)
    if d is None:
        raise HTTPException(404, f"unknown entity {name!r}")
    return d


# -------------------------------------------------------------------- ask

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    meetings: Optional[List[str]] = None
    # auto: today's behaviour. graph: Cypher only, no fallback. transcript:
    # retrieval only, no Cypher. "cypher" / "retrieval" are the older names.
    mode: Literal["auto", "graph", "transcript", "cypher", "retrieval"] = "auto"


ASK_MODES = {"auto": "auto", "graph": "cypher", "cypher": "cypher", "transcript": "retrieval", "retrieval": "retrieval"}


@app.post("/ask")
def ask(req: AskRequest):
    mode = ASK_MODES[req.mode]
    if config.SIMILARITY_FLOOR is None and mode != "cypher":
        raise HTTPException(503, "similarity floor not tuned yet")
    try:
        out = ask_mod.ask(req.question, _check_meetings(req.meetings), mode)
    except HTTPException:
        raise
    except (ServiceUnavailable, SessionExpired, AuthError):
        raise                            # the Neo4j handler: "Neo4j is not reachable"
    except Exception as e:               # never a bare 500 or a stack trace on the Ask screen
        raise HTTPException(500, f"The question could not be answered ({type(e).__name__}). Try again.")
    out["mode_requested"] = req.mode
    return out


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    useful: bool
    mode: Optional[str] = None
    meetings: Optional[List[str]] = None
    lines_returned: Optional[int] = None


@app.post("/ask/feedback", status_code=201)
def ask_feedback(req: FeedbackRequest):
    """Append-only, its own file (config.ASK_FEEDBACK); never part of the held-out QA."""
    row = {"at": ingest.utc_now(), "graph": config.GRAPH_NAME, **req.model_dump()}
    config.ASK_FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    with config.ASK_FEEDBACK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return {"ok": True}


# ----------------------------------------------------------------- labels

class SampleRequest(BaseModel):
    seed: int = labels.SAMPLE_SEED


class LabelRequest(BaseModel):
    triple_id: str
    judgement: Literal["correct", "wrong", "unsure"]
    annotator: str
    error_type: Optional[str] = None
    note: Optional[str] = None


def _label_call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except labels.LabelError as e:
        raise HTTPException(e.status, str(e))


@app.get("/labels/options")
def label_options():
    real = (config.RESULTS / "triple_labels.jsonl").resolve()
    return {"judgements": labels.JUDGEMENTS,
            "error_types": [{"id": k, "label": v} for k, v in labels.ERROR_TYPES.items()],
            "demo_mode": config.TRIPLE_LABELS.resolve() != real,
            "labels_file": config.TRIPLE_LABELS.name}


@app.post("/labels/sample")
def label_sample_create(req: SampleRequest = SampleRequest()):
    return _label_call(labels.create_sample, req.seed)


@app.get("/labels/sample")
def label_sample_get():
    s = labels.load_sample()
    if s is None:
        raise HTTPException(404, "no label sample drawn yet")
    return {**s, "committed": labels.sample_committed()}


@app.post("/labels", status_code=201)
def label_add(req: LabelRequest):
    return _label_call(labels.add_label, req.triple_id, req.judgement, req.annotator,
                       req.error_type, req.note)


@app.get("/labels/summary")
def label_summary():
    return labels.summary()
