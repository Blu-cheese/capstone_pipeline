"""
Upload jobs (TRACK_A_UI_FINAL.md run 1, Phase 3; spec §2.2).

POST /meetings creates a job; one runs at a time, in a background thread.

  diarize           audio only (skipped for a diarized transcript)
  parse             the CLI's parser; a ParseError stops the job here
  confirm_speakers  one naming call proposes names from the attendee list;
                    the job then WAITS for a person to confirm or change them
  extract           the CLI's extractor, window i of n (run_meeting)
  resolve           the CLI's resolver, seeded with the graph's names
  write             one transaction (ingest.write_meeting), then the folder

Nothing is written to Neo4j unless every earlier stage passed. Job state is
saved to results/track_a/jobs/<job_id>/job.json after every change.
"""
import contextlib
import io
import json
import re
import shutil
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import config, guards, meetings

STAGES = ["diarize", "parse", "confirm_speakers", "extract", "resolve", "write"]
NOT_ATTENDEE = "__not_attendee__"
ACTIVE = ("queued", "running", "waiting")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class JobError(Exception):
    def __init__(self, status: int, message: str, code: str = ""):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


class Cancelled(Exception):
    pass


@dataclass
class Deps:
    """Everything a job needs from outside. Tests pass fakes for all of it."""
    diarize: Callable                 # (audio_path, workdir) -> transcript path
    propose: Callable                 # (transcript, attendees) -> (mapping, sources, warnings)
    make_extractor: Callable          # (model_id) -> extractor
    existing_meetings: Callable       # () -> [meeting_id]
    existing_entities: Callable       # () -> [(name, type)]
    embed: Callable                   # ([text]) -> [vector]
    embed_model: str
    write: Callable                   # (meeting_id, date, triples, chunk_rows, triple_chunks, replace) -> dict
    models: Callable                  # () -> [model dict]


def default_deps() -> Deps:
    from . import embeddings, ingest

    def propose(transcript, attendees):
        from preprocessing.speaker_naming import resolve_speakers
        config.llm_guard("speaker naming")
        info: Dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            mapping = resolve_speakers(transcript, model=config.LLM_MODEL, roster=attendees,
                                       info=info, apply=False)
        return mapping, info.get("sources", {}), info.get("warnings", [])

    def make_extractor(model_id):
        config.llm_guard("extraction")
        return ingest.make_extractor(model_id)

    return Deps(diarize=ingest.diarize, propose=propose, make_extractor=make_extractor,
                existing_meetings=ingest.existing_meetings, existing_entities=ingest.existing_entities,
                embed=embeddings.embed, embed_model=embeddings.MODEL_NAME, write=ingest.write_meeting,
                models=ingest.models)


def _now() -> float:
    return round(time.time(), 1)


@dataclass
class Job:
    job_id: str
    meeting_id: str
    kind: str                         # "audio" | "transcript"
    filename: str
    model: str
    date: str
    attendees: List[str]
    replace: bool
    graph: str
    status: str = "queued"            # queued | running | waiting | done | failed | cancelled
    created_at: float = field(default_factory=_now)
    finished_at: Optional[float] = None
    stages: Dict[str, Dict] = field(default_factory=dict)
    speakers: List[Dict] = field(default_factory=list)       # the proposal, one card per voice
    confirmed: Optional[Dict[str, str]] = None
    error: Optional[Dict] = None
    result: Optional[Dict] = None

    def __post_init__(self):
        if not self.stages:
            self.stages = {s: {"status": "pending", "counter": None, "started_at": None,
                               "finished_at": None, "elapsed_s": None, "warnings": [], "error": None}
                           for s in STAGES}

    def to_dict(self) -> Dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        end = self.finished_at or _now()
        d["elapsed_s"] = round(end - self.created_at, 1)
        d["stage_order"] = STAGES
        d["current_stage"] = next((s for s in STAGES if self.stages[s]["status"] in ("running", "waiting")), None)
        d["nothing_written"] = self.status in ("failed", "cancelled") and not (self.result or {}).get("written")
        return d


def _samples(utts) -> List[Dict]:
    """Two lines that show what this voice sounds like: the first two with at
    least six words, else the first two."""
    long = [u for u in utts if len(u.text.split()) >= 6]
    pick = (long or utts)[:2]
    return [{"timestamp": meetings.fmt_ts(u.start_time), "start": u.start_time, "text": u.text} for u in pick]


class Runner:
    def __init__(self, deps: Optional[Deps] = None, jobs_dir: Optional[Path] = None):
        self._deps = deps
        self.jobs_dir = Path(jobs_dir or config.JOBS_DIR)
        self.lock = threading.RLock()
        self.jobs: Dict[str, Job] = {}
        self._events: Dict[str, threading.Event] = {}
        self._cancel: Dict[str, bool] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._load()

    @property
    def deps(self) -> Deps:
        if self._deps is None:
            self._deps = default_deps()
        return self._deps

    # ------------------------------------------------------------ state
    def _load(self):
        """Earlier jobs, for display. A job that was active when the backend
        stopped can't resume: it is marked failed."""
        if not self.jobs_dir.exists():
            return
        for p in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                d.pop("elapsed_s", None), d.pop("stage_order", None)
                d.pop("current_stage", None), d.pop("nothing_written", None)
                job = Job(**d)
            except Exception:
                continue
            if job.status in ACTIVE:
                job.status = "failed"
                job.error = {"stage": None, "message": "the backend restarted during this job; upload again"}
                job.finished_at = _now()
                self._save(job)
            self.jobs[job.job_id] = job

    def _save(self, job: Job):
        d = self.jobs_dir / job.job_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(job.to_dict(), indent=1) + "\n", encoding="utf-8")

    def _stage(self, job: Job, name: str, **kw):
        with self.lock:
            st = job.stages[name]
            if kw.get("status") == "running" and st["started_at"] is None:
                st["started_at"] = _now()
            if kw.get("status") in ("done", "failed", "skipped", "cancelled"):
                st["finished_at"] = _now()
                if st["started_at"] is not None:
                    st["elapsed_s"] = round(st["finished_at"] - st["started_at"], 1)
            for k, v in kw.items():
                if k == "warnings":
                    st["warnings"].extend(v)
                else:
                    st[k] = v
            self._save(job)

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def active(self) -> Optional[Job]:
        with self.lock:
            return next((j for j in self.jobs.values() if j.status in ACTIVE), None)

    def recent(self, n: int = 5, graph: Optional[str] = None) -> List[Job]:
        """The n newest jobs; with `graph`, only jobs run on that graph (a job run on the
        demo copy must not show while the backend is on the measured graph, or back)."""
        js = [j for j in self.jobs.values() if graph is None or j.graph == graph]
        return sorted(js, key=lambda j: -j.created_at)[:n]

    # ----------------------------------------------------------- submit
    def submit(self, *, meeting_id: str, kind: str, filename: str, data: bytes, model: str,
               date: str, attendees: List[str], replace: bool) -> Job:
        with self.lock:
            busy = self.active()
            if busy:
                raise JobError(409, f"another job is {busy.status} ({busy.meeting_id}); one job runs at a time",
                               "busy")
            try:
                guards.check_meeting_write(meeting_id, replace, self.deps.existing_meetings())
            except guards.WriteRefused as e:
                raise JobError(409 if e.code in ("frozen_meeting", "exists") else 400, str(e), e.code)
            if kind not in ("audio", "transcript"):
                raise JobError(400, "kind must be 'audio' or 'transcript'")
            ext = Path(filename or "").suffix.lower()
            allowed = config.AUDIO_EXTS if kind == "audio" else config.TRANSCRIPT_EXTS
            if ext not in allowed:
                raise JobError(400, f"a {kind} upload must be one of {', '.join(allowed)} (got {ext or 'no extension'})")
            if not data:
                raise JobError(400, "the uploaded file is empty")
            if len(data) > config.UPLOAD_MAX_BYTES:
                raise JobError(413, f"the file is larger than {config.UPLOAD_MAX_BYTES // (1024 * 1024)} MB")
            known = {m["id"]: m for m in self.deps.models()}
            if model not in known:
                raise JobError(400, f"unknown model {model!r}")
            if not known[model]["available"]:
                raise JobError(400, f"{known[model]['label']} is not available: {known[model]['unavailable_reason']}")
            if date and not DATE.match(date):
                raise JobError(400, "the meeting date must be YYYY-MM-DD")
            names = [a.strip() for a in attendees if a and a.strip()]
            if not names:
                raise JobError(400, "add at least one attendee: speaker names are proposed from the attendee list")
            if len({n.lower() for n in names}) != len(names):
                raise JobError(400, "an attendee is listed twice")

            job = Job(job_id=uuid.uuid4().hex[:12], meeting_id=meeting_id, kind=kind, filename=Path(filename).name,
                      model=model, date=date or "", attendees=names, replace=bool(replace), graph=config.GRAPH_NAME)
            work = self.jobs_dir / job.job_id
            work.mkdir(parents=True, exist_ok=True)
            (work / f"input{ext}").write_bytes(data)
            self.jobs[job.job_id] = job
            self._events[job.job_id] = threading.Event()
            self._cancel[job.job_id] = False
            self._save(job)
            t = threading.Thread(target=self._run, args=(job,), name=f"job-{job.job_id}", daemon=True)
            self._threads[job.job_id] = t
            t.start()
            return job

    # ---------------------------------------------- confirm and cancel
    def confirm(self, job_id: str, mapping: Dict[str, str]) -> Job:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise JobError(404, f"unknown job {job_id}")
            if job.status != "waiting" or job.stages["confirm_speakers"]["status"] != "waiting":
                raise JobError(409, f"the job is {job.status}, not waiting for speakers")
            labels = [s["label"] for s in job.speakers]
            if set(mapping) != set(labels):
                raise JobError(400, f"give a choice for every voice: {', '.join(labels)}")
            chosen = [v for v in mapping.values() if v != NOT_ATTENDEE]
            bad = [v for v in chosen if v not in job.attendees]
            if bad:
                raise JobError(400, f"not on the attendee list: {', '.join(sorted(set(bad)))}")
            twice = sorted({v for v in chosen if chosen.count(v) > 1})
            if twice:
                raise JobError(400, f"each attendee can be one voice at most: {', '.join(twice)} is chosen twice",
                               "attendee_twice")
            if not chosen:
                raise JobError(400, "map at least one voice to an attendee")
            job.confirmed = dict(mapping)
            self._save(job)
            self._events[job_id].set()
            return job

    def cancel(self, job_id: str) -> Job:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise JobError(404, f"unknown job {job_id}")
            if job.status not in ACTIVE:
                raise JobError(409, f"the job is already {job.status}")
            if job.stages["write"]["status"] == "running":
                raise JobError(409, "the job is writing to the graph and can't be cancelled now")
            self._cancel[job_id] = True
            self._events[job_id].set()
            return job

    def _check_cancel(self, job: Job):
        if self._cancel.get(job.job_id):
            raise Cancelled()

    # -------------------------------------------------------------- run
    def _run(self, job: Job):
        from preprocessing.transcript_parser import ParseError, parse_transcript
        work = self.jobs_dir / job.job_id
        stage = None
        try:
            with self.lock:
                job.status = "running"
                self._save(job)
            inp = next(work.glob("input.*"))

            stage = "diarize"
            if job.kind == "transcript":
                self._stage(job, stage, status="skipped")
                transcript_file = inp
            else:
                self._stage(job, stage, status="running")
                transcript_file = Path(self.deps.diarize(inp, work))
                self._stage(job, stage, status="done")
            self._check_cancel(job)

            stage = "parse"
            self._stage(job, stage, status="running")
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    transcript = parse_transcript(str(transcript_file), job.meeting_id, prefer_srt=False)
            except ParseError as e:
                d = e.to_dict()
                self._stage(job, stage, status="failed", error=d)
                return self._finish(job, "failed", {"stage": stage, "message": d.get("message", str(e)), "parse": d})
            labels = sorted({u.speaker_id for u in transcript.utterances})
            self._stage(job, stage, status="done", counter={"done": len(transcript.utterances), "total": None,
                                                           "unit": "speaker turns", "voices": len(labels)})
            self._check_cancel(job)

            stage = "confirm_speakers"
            self._stage(job, stage, status="running")
            warns = []
            if len(labels) < len(job.attendees):
                warns.append({"label": None, "kind": "fewer_voices",
                              "message": f"{len(labels)} voices for {len(job.attendees)} attendees: diarization may "
                                         f"have merged two people, or someone didn't speak"})
            try:
                mapping, sources, naming_warnings = self.deps.propose(transcript, job.attendees)
            except Exception as e:     # a failed naming call is not fatal: a person names the voices
                mapping, sources, naming_warnings = {}, {}, []
                warns.append({"label": None, "kind": "naming_failed",
                              "message": f"names could not be proposed ({type(e).__name__}); choose them by hand"})
            by_label = {}
            for u in transcript.utterances:
                by_label.setdefault(u.speaker_id, []).append(u)
            cards = []
            for lab in labels:
                name = mapping.get(lab)
                if name not in job.attendees:
                    name = None                      # proposals come only from the attendee list
                cards.append({"label": lab, "turns": len(by_label[lab]), "samples": _samples(by_label[lab]),
                              "proposed": name, "source": sources.get(lab) if name else None,
                              "warnings": [w for w in naming_warnings if w.get("label") == lab]})
            with self.lock:
                job.speakers = cards
                job.status = "waiting"
            self._stage(job, stage, status="waiting", warnings=warns + naming_warnings)
            self._events[job.job_id].wait()
            self._check_cancel(job)
            with self.lock:
                job.status = "running"
            confirmed = {lab: name for lab, name in job.confirmed.items() if name != NOT_ATTENDEE}
            self._stage(job, stage, status="done",
                        counter={"done": len(confirmed), "total": len(labels), "unit": "voices named"})

            stage = "extract"
            self._stage(job, stage, status="running", counter={"done": 0, "total": None, "unit": "windows"})
            import pipeline
            from preprocessing.entity_resolution import EntityResolver
            from . import ingest
            resolver = EntityResolver(roster_names=job.attendees)
            ingest.seed_resolver(resolver, self.deps.existing_entities())
            extractor = self.deps.make_extractor(job.model)
            staging = work / "out"
            staging.mkdir(exist_ok=True)

            def progress(name, done, total):
                self._check_cancel(job)
                if name == "extract":
                    self._stage(job, "extract", counter={"done": done, "total": total, "unit": "windows"})
                elif name == "resolve":
                    self._stage(job, "extract", status="done")
                    self._stage(job, "resolve", status="running")

            with contextlib.redirect_stdout(io.StringIO()):
                triples = pipeline.run_meeting(
                    transcript, extractor, resolver, None, speaker_map=confirmed,
                    window_size=config.WINDOW_SIZE, overlap=config.WINDOW_OVERLAP,
                    meeting_date=job.date, triples_path=staging / "triples.json", on_progress=progress)
            if job.stages["extract"]["status"] == "running":     # no triples: resolve never reported
                self._stage(job, "extract", status="done")
                self._stage(job, "resolve", status="running")
            cov = extractor.coverage_report() if hasattr(extractor, "coverage_report") else None
            stage = "resolve"
            aliases = ingest.resolver_aliases(resolver)
            self._stage(job, stage, status="done", counter={"done": len(triples), "total": None, "unit": "triples"})
            if cov and cov.get("windows_failed"):
                self._stage(job, "extract", warnings=[{"label": None, "kind": "windows_failed",
                                                        "message": f"{cov['windows_failed']} window(s) failed to extract"}])
            if not triples:
                raise RuntimeError("no triples were extracted, so there is nothing to write")
            self._check_cancel(job)

            stage = "write"
            self._stage(job, stage, status="running")
            fresh = parse_transcript(str(transcript_file), job.meeting_id, prefer_srt=False)
            chunk_list = meetings.build_chunks(job.meeting_id, fresh, confirmed)
            raw = json.loads((staging / "triples.json").read_text(encoding="utf-8"))
            utts = [meetings.Utterance(i, u.speaker_id, confirmed.get(u.speaker_id, u.speaker_id),
                                       u.start_time, u.end_time, u.text) for i, u in enumerate(fresh.utterances)]
            views = meetings.build_triples(job.meeting_id, raw, chunk_list, utts, "n")
            vectors = self.deps.embed([c.embed_text for c in chunk_list])
            rows = ingest.chunk_rows(chunk_list, vectors, self.deps.embed_model)
            counts = self.deps.write(job.meeting_id, job.date, triples, rows,
                                     [v.chunk_ids for v in views], job.replace)
            with self.lock:
                job.result = {"written": True, **(counts or {}), "triples": len(triples), "chunks": len(rows)}
            ext = transcript_file.suffix.lower()
            shutil.copyfile(transcript_file, staging / f"transcript{ext}")
            if job.kind == "audio":
                shutil.copyfile(inp, staging / f"audio{inp.suffix.lower()}")
            (staging / "speaker_map.json").write_text(json.dumps(confirmed, indent=2) + "\n", encoding="utf-8")
            (staging / "aliases.json").write_text(json.dumps(aliases, indent=2) + "\n", encoding="utf-8")
            if cov:
                (staging / "coverage.json").write_text(json.dumps(cov, indent=2) + "\n", encoding="utf-8")
            manifest = {
                "meeting_id": job.meeting_id, "date": job.date, "model": job.model, "attendees": job.attendees,
                "graph": job.graph, "job_id": job.job_id, "written_at": ingest.utc_now(),
                "transcript_file": f"transcript{ext}", "replaced": job.replace, "kind": job.kind,
                "speaker_map": confirmed, "result": job.result, "coverage": cov,
                "stage_elapsed_s": {s: job.stages[s]["elapsed_s"] for s in STAGES},
            }
            ingest.save_folder(job.meeting_id, staging, manifest)
            meetings.invalidate()
            self._stage(job, stage, status="done", counter={"done": len(triples), "total": len(triples),
                                                            "unit": "triples written"})
            return self._finish(job, "done", None)
        except Cancelled:
            if stage:
                self._stage(job, stage, status="cancelled")
            return self._finish(job, "cancelled", {"stage": stage, "message": "cancelled by the user"})
        except Exception as e:
            if stage and job.stages[stage]["status"] not in ("failed",):
                self._stage(job, stage, status="failed", error={"message": f"{type(e).__name__}: {e}"})
            return self._finish(job, "failed", {"stage": stage, "message": f"{type(e).__name__}: {e}",
                                                "trace": traceback.format_exc()[-1500:]})

    def _finish(self, job: Job, status: str, error: Optional[Dict]):
        with self.lock:
            job.status = status
            job.error = error
            job.finished_at = _now()
            for s in STAGES:
                if job.stages[s]["status"] in ("pending", "waiting", "running") and status != "done":
                    job.stages[s]["status"] = "not_run" if job.stages[s]["status"] == "pending" else status
            self._save(job)
        return job


_runner: Optional[Runner] = None


def runner() -> Runner:
    global _runner
    if _runner is None:
        _runner = Runner()
    return _runner
