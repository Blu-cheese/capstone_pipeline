"""
Track A backend (TRACK_A_UI_SPEC.md §2). Run from capstone_pipeline:

    app/backend/venv/bin/python -m uvicorn app.backend.main:app --port 8000

Demo scope: the 5 frozen meetings plus queries. The upload / jobs path
(§2.2) is optional and not built yet.
"""
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from neo4j.exceptions import AuthError, ServiceUnavailable, SessionExpired
from pydantic import BaseModel, Field

from utils.env import load_env

load_env()   # Gemini key etc. from capstone_pipeline/.env, same as the CLI

from . import ask as ask_mod  # noqa: E402
from . import config, read_api  # noqa: E402

app = FastAPI(title="Meeting KG backend", version="0.1")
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
    bad = [m for m in ids if m not in config.FROZEN_MEETINGS]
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
    return read_api.meeting_list()


@app.get("/meetings/{meeting_id}")
def meeting(meeting_id: str):
    d = read_api.meeting_detail(meeting_id)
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
    mode: Literal["auto", "cypher", "retrieval"] = "auto"


@app.post("/ask")
def ask(req: AskRequest):
    if config.SIMILARITY_FLOOR is None and req.mode != "cypher":
        raise HTTPException(503, "similarity floor not tuned yet")
    return ask_mod.ask(req.question, _check_meetings(req.meetings), req.mode)
