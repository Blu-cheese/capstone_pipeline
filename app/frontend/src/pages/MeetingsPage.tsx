import { useCallback, useEffect, useRef, useState, type DragEvent, type FormEvent, type KeyboardEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, ApiError, STAGE_LABELS, type Job, type MeetingsResp, type ModelInfo, type StageName } from "../api";
import { errorKind, StatePanel } from "../components/Layout";
import { useHealth } from "../components/health";

const POLL_MS = 2000;
const ACTIVE = new Set(["queued", "running", "waiting"]);

function stageDetail(job: Job, s: StageName): string {
  const st = job.stages[s];
  const t = st.elapsed_s != null ? ` · ${st.elapsed_s}s` : "";
  if (st.status === "skipped") return s === "diarize" ? "skipped: diarized transcript uploaded" : "skipped";
  if (st.status === "waiting") return "paused for you";
  if (st.status === "not_run") return "not run";
  const c = st.counter;
  if (s === "extract" && c?.total) return `window ${c.done} of ${c.total}${t}`;
  if (s === "parse" && c) return `${c.done} speaker turns, ${c.voices} voices${t}`;
  if (c) return `${c.done}${c.total ? ` of ${c.total}` : ""} ${c.unit}${t}`;
  return `${st.status}${t}`;
}

function JobTracker({ job, onCancel }: { job: Job; onCancel: () => void }) {
  const done = job.stage_order.filter((s) => ["done", "skipped"].includes(job.stages[s].status)).length;
  // Naming warnings matter until a person has confirmed the speakers; other stages' warnings always show.
  const warnings = job.stage_order
    .filter((s) => s !== "confirm_speakers" || job.stages.confirm_speakers.status === "waiting")
    .flatMap((s) => job.stages[s].warnings.map((w) => ({ ...w, stage: s })));
  const parseErr = job.stages.parse.error as { message?: string; failures?: { check: string; message: string }[] } | null;
  const failed = job.status === "failed" || job.status === "cancelled";
  return (
    <div className="card pad stack" style={{ gap: 12 }} aria-live="polite">
      <div className="row" style={{ justifyContent: "space-between", alignItems: "baseline" }}>
        <h2>{job.meeting_id} <span className="muted small">({job.kind === "audio" ? "audio" : "diarized transcript"})</span></h2>
        <span className="mono xsmall muted">{job.elapsed_s}s · step {done} of {job.stage_order.length}</span>
      </div>
      <ol className="stages">
        {job.stage_order.map((s) => {
          const st = job.stages[s];
          return (
            <li key={s} className={st.status}>
              <span className={`sdot ${st.status}`} />
              {STAGE_LABELS[s]}
              {s === "confirm_speakers" && st.status === "waiting" && (
                <Link to={`/jobs/${job.job_id}/speakers`} className="small" style={{ fontWeight: 600 }}>Review now</Link>
              )}
              <span className="sdetail">{stageDetail(job, s)}</span>
            </li>
          );
        })}
      </ol>
      <div className="progress">
        <div style={{ width: `${(100 * done) / job.stage_order.length}%` }} />
      </div>
      {job.status === "failed" && (
        <div className="warning-slot bad" role="alert">
          <div style={{ fontWeight: 600 }}>
            Failed at {job.error?.stage ? STAGE_LABELS[job.error.stage as StageName] ?? job.error.stage : "an unknown stage"}.
            {job.nothing_written && " Nothing was written to the graph."}
          </div>
          {parseErr?.failures?.length
            ? parseErr.failures.map((f) => <div key={f.check} className="mono xsmall">ParseError ({f.check}): {f.message}</div>)
            : <div className="xsmall">{job.error?.message}</div>}
        </div>
      )}
      {job.status === "cancelled" && (
        <div className="warning-slot" role="status">Cancelled{job.error?.stage ? ` during ${STAGE_LABELS[job.error.stage as StageName]}` : ""}. Nothing was written to the graph.</div>
      )}
      {job.status === "done" && (
        <div className="warning-slot" role="status">
          Written: {job.result?.triples} triples, {job.result?.chunks} indexed chunks.{" "}
          <Link to={`/meetings/${job.meeting_id}`}>Open {job.meeting_id}</Link>
        </div>
      )}
      {!failed && warnings.length > 0 && (
        <div className="warning-slot" style={{ background: "var(--warn-bg)", color: "var(--warn-text)" }} role="status">
          {warnings.map((w, i) => (
            <div key={i}>{w.label ? <span className="mono">{w.label}{w.name ? ` → ${w.name}` : ""}: </span> : null}{w.message}</div>
          ))}
        </div>
      )}
      {ACTIVE.has(job.status) && job.stages.write.status !== "running" && (
        <button type="button" className="btn btn-secondary" onClick={onCancel}>Cancel job</button>
      )}
    </div>
  );
}

function AddMeeting({ models, onStarted, busy }: { models: ModelInfo[]; onStarted: (j: Job) => void; busy: boolean }) {
  const [kind, setKind] = useState<"transcript" | "audio">("transcript");
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [date, setDate] = useState("");
  const [attendees, setAttendees] = useState<string[]>([]);
  const [draft, setDraft] = useState("");
  const [model, setModel] = useState("");
  const [replace, setReplace] = useState(false);
  const [drag, setDrag] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!model && models.length) setModel((models.find((m) => m.default) ?? models[0]).id);
  }, [models, model]);

  const accept = kind === "audio" ? ".mp3,.wav,.m4a" : ".srt,.txt";
  const addAttendee = (raw: string) => {
    const parts = raw.split(",").map((x) => x.trim()).filter(Boolean);
    setAttendees((cur) => [...cur, ...parts.filter((p) => !cur.some((c) => c.toLowerCase() === p.toLowerCase()))]);
    setDraft("");
  };
  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === ",") { e.preventDefault(); if (draft.trim()) addAttendee(draft); }
    if (e.key === "Backspace" && !draft && attendees.length) setAttendees(attendees.slice(0, -1));
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault(); setDrag(false);
    if (e.dataTransfer.files?.[0]) setFile(e.dataTransfer.files[0]);
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    setErr(null);
    const all = draft.trim() ? [...attendees, ...draft.split(",").map((x) => x.trim()).filter(Boolean)] : attendees;
    if (!file) return setErr(`Choose ${kind === "audio" ? "an audio file" : "a diarized transcript (.srt or .txt)"} first.`);
    if (!name.trim()) return setErr("Give the meeting a name, e.g. meeting_006.");
    if (!all.length) return setErr("Add at least one attendee: speaker names are proposed from this list.");
    const f = new FormData();
    f.append("file", file);
    f.append("meeting_id", name.trim());
    f.append("kind", kind);
    f.append("model", model);
    f.append("date", date);
    f.append("attendees", JSON.stringify(all));
    f.append("replace", String(replace));
    setSending(true);
    api.upload(f)
      .then((j) => { onStarted(j); setFile(null); setDraft(""); })
      .catch((x) => setErr(x instanceof ApiError ? x.message : String(x)))
      .finally(() => setSending(false));
  };

  return (
    <form className="stack" style={{ gap: 16 }} onSubmit={submit}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h1>Add a meeting</h1>
        <div className="seg" role="group" aria-label="Upload type">
          <button type="button" className={kind === "audio" ? "on" : ""} onClick={() => { setKind("audio"); setFile(null); }}>Audio</button>
          <button type="button" className={kind === "transcript" ? "on" : ""} onClick={() => { setKind("transcript"); setFile(null); }}>Diarized transcript</button>
        </div>
      </div>
      <label className={`dropzone ${drag ? "active" : ""}`}
             onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}>
        <input ref={fileRef} type="file" accept={accept} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#5E5E5A" strokeWidth="1.6" aria-hidden="true">
          <path d="M12 3v12M7 8l5-5 5 5M4 17v3h16v-3" />
        </svg>
        {file
          ? <span style={{ fontWeight: 500, color: "var(--text)" }}>{file.name} <span className="muted small">({Math.round(file.size / 1024)} KB)</span></span>
          : <span style={{ fontWeight: 500, color: "var(--text)" }}>
              {kind === "audio" ? "Drop the meeting audio here (.mp3, .wav, .m4a)" : "Drop a diarized transcript here (.srt or .txt)"}
            </span>}
        <span className="small">
          {kind === "audio"
            ? "Diarization runs on this Mac at 2 to 3 times the audio length."
            : "Speaker turns from whisper-diarization. Diarization is skipped."} Or click to choose a file.
        </span>
      </label>
      <div className="card pad stack" style={{ gap: 14 }}>
        <div className="row" style={{ gap: 12, alignItems: "flex-start" }}>
          <label className="field grow">
            Meeting name
            <input type="text" placeholder="meeting_006" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="field" style={{ width: 150 }}>
            Meeting date
            <input type="date" value={date} onChange={(e) => setDate(e.target.value)}
                   style={{ height: 40, font: "inherit", border: "1px solid var(--control)", borderRadius: 6, padding: "0 8px" }} />
          </label>
        </div>
        <div className="field">
          <label htmlFor="att-input">Attendees</label>
          <div className="chips" onClick={() => document.getElementById("att-input")?.focus()}>
            {attendees.map((a) => (
              <span key={a} className="chip-x">{a}
                <button type="button" aria-label={`Remove ${a}`} onClick={() => setAttendees(attendees.filter((x) => x !== a))}>×</button>
              </span>
            ))}
            <input id="att-input" type="text" placeholder={attendees.length ? "" : "Type a name, press Enter"} value={draft}
                   onChange={(e) => setDraft(e.target.value)} onKeyDown={onKey} onBlur={() => draft.trim() && addAttendee(draft)} />
          </div>
          <span className="xsmall muted" style={{ fontWeight: 400 }}>Speaker names are only ever proposed from this list.</span>
        </div>
        <label className="field">
          Extraction model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {models.map((m) => (
              <option key={m.id} value={m.id} disabled={!m.available}>
                {m.label}{m.note ? ` (${m.note})` : ""}{m.available ? "" : ` — unavailable: ${m.unavailable_reason}`}
              </option>
            ))}
          </select>
        </label>
        <label className="cb small">
          <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} />
          Replace the existing meeting with this name
        </label>
        {err && <div className="banner errbox" role="alert">{err}</div>}
        <button type="submit" className="btn btn-primary" disabled={busy || sending}>
          {busy ? "A job is running" : sending ? "Uploading…" : "Process"}
        </button>
      </div>
    </form>
  );
}

const MODEL_SHORT: Record<string, string> = {
  "gemini-2.5-flash-lite": "Flash-Lite", "gemini-3.8-flash": "3.8 Flash", "llama3.1:8b": "Llama 3.1 8B",
};

const STATUS_CHIP: Record<string, string> = {
  "In graph": "", Reprocessed: "accent", "Waiting for you": "accent", Processing: "", Failed: "bad", "Not in graph": "warn",
};

export function MeetingsPage() {
  const { status, refresh } = useHealth();
  const navigate = useNavigate();
  const [data, setData] = useState<MeetingsResp | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [search, setSearch] = useState("");

  const load = useCallback(() => {
    setError(null);
    api.meetings().then(setData).catch(setError);
  }, []);

  useEffect(() => {
    if (status !== "ok" && status !== "empty") return;
    load();
    api.models().then((r) => setModels(r.models)).catch(() => setModels([]));
    api.jobCurrent().then((r) => setJob(r.job)).catch(() => {});
  }, [status, load]);

  // Poll the job every 2 s while it is active; reload the table when it ends.
  useEffect(() => {
    if (!job || !ACTIVE.has(job.status)) return;
    const t = setInterval(() => {
      api.job(job.job_id).then((j) => {
        setJob(j);
        if (!ACTIVE.has(j.status)) load();
      }).catch(() => {});
    }, POLL_MS);
    return () => clearInterval(t);
  }, [job, load]);

  if ((status === "backend_down" || status === "neo4j_down" || status === "loading") && !data) {
    return <StatePanel kind={status} onRetry={refresh} />;
  }
  const kind = error && !data ? errorKind(error) : null;
  if (kind) return <StatePanel kind={kind} onRetry={() => { setError(null); refresh(); }} detail={(error as Error).message} />;

  const q = search.trim().toLowerCase();
  const rows = (data?.meetings ?? []).map((m) => ({ ...m }));
  if (job && ACTIVE.has(job.status) || job?.status === "failed") {
    const st = job!.status === "waiting" ? "Waiting for you" : job!.status === "failed" ? "Failed" : "Processing";
    const existing = rows.find((r) => r.meeting_id === job!.meeting_id);
    if (existing) existing.status = st;
    else rows.unshift({ meeting_id: job!.meeting_id, date: job!.date || null, duration: "–", duration_s: 0, speakers: job!.attendees,
                        speaker_count: job!.attendees.length, model: job!.model, relations: 0, entities: 0, chunks: 0, status: st });
  }
  const shown = rows.filter(
    (m) => !q || m.meeting_id.includes(q) || (m.date ?? "").includes(q) || m.speakers.some((s) => s.toLowerCase().includes(q)),
  );
  const p = data?.pipeline;
  const share = data?.summary.discussed_share;
  const busy = !!job && ACTIVE.has(job.status);

  const cancel = () => job && api.cancelJob(job.job_id).then(setJob).catch((e) => alert((e as Error).message));

  return (
    <main className="page" style={{ gap: 24 }}>
      <section className="add-col">
        <AddMeeting models={models} busy={busy} onStarted={(j) => setJob(j)} />
        {job ? (
          <JobTracker job={job} onCancel={cancel} />
        ) : p && (
          <div className="card pad stack" style={{ gap: 12 }}>
            <div className="row" style={{ justifyContent: "space-between", alignItems: "baseline" }}>
              <h2>{p.label}</h2>
              <span className="mono xsmall muted">no upload yet</span>
            </div>
            <ol className="stages">
              {p.stages.map((s) => (
                <li key={s.stage}><span className={`sdot ${s.status}`} />{STAGE_LABELS[s.stage as StageName] ?? s.stage}
                  <span className="sdetail">{s.detail}</span></li>
              ))}
            </ol>
            <div className="warning-slot" role="status">
              The last pipeline run over the 5 frozen meetings. An upload shows its own stages here, live.
            </div>
          </div>
        )}
      </section>

      <section className="list-col">
        <div className="row" style={{ gap: 12 }}>
          <h1 className="grow">Meetings</h1>
          <label htmlFor="search" style={{ position: "absolute", left: -9999 }}>Search meetings</label>
          <input id="search" type="search" placeholder="Search meetings, dates, people" value={search}
                 onChange={(e) => setSearch(e.target.value)} style={{ width: 280, maxWidth: "100%" }} />
        </div>
        {status === "empty" && <div className="banner">The graph is empty: Neo4j holds no entities. Upload a meeting, or restore the graph (docs/DEMO.md).</div>}
        <div className="stats">
          <div className="card stat"><div className="k">Meetings</div><div className="v">{data?.summary.meetings ?? "–"}</div></div>
          <div className="card stat"><div className="k">Entities</div><div className="v">{data?.summary.entities ?? "–"}</div></div>
          <div className="card stat"><div className="k">Relations</div><div className="v">{data?.summary.relations ?? "–"}</div></div>
          <div className="card stat"><div className="k"><span className="mono">discussed</span> share</div>
            <div className="v">{share != null ? `${(100 * share).toFixed(1)}%` : "–"}</div>
            <div className="s">{data?.summary.discussed ?? "–"} edges</div></div>
        </div>
        {data?.measured && (
          <p className="measured-line">
            {data.graph_name === "measured" ? "This is the measured graph: " : `Live graph: ${data.graph_name}. The measured graph: `}
            362 entities, 469 relations, precision 47% on 30 sampled triples.
          </p>
        )}
        <div className="card" style={{ overflowX: "auto" }}>
          <table className="data">
            <thead>
              <tr>
                <th>Meeting</th><th>Date</th><th>Length</th><th>Speakers</th><th>Entities / relations</th><th>Model</th><th>Status</th>
              </tr>
            </thead>
            <tbody>
              {!data && <tr><td colSpan={7}>Loading meetings…</td></tr>}
              {data && shown.length === 0 && <tr><td colSpan={7}>{q ? `No meetings match “${search}”.` : "No meetings in this graph yet."}</td></tr>}
              {shown.map((m) => {
                const inGraph = m.status === "In graph" || m.status === "Reprocessed";
                const go = () => inGraph ? navigate(`/meetings/${m.meeting_id}`)
                  : m.status === "Waiting for you" && job ? navigate(`/jobs/${job.job_id}/speakers`) : undefined;
                return (
                  <tr key={m.meeting_id} className="click" onClick={go}>
                    <td><span style={{ fontWeight: 500, color: "var(--accent)" }}>{m.meeting_id}</span></td>
                    <td className="nw">{m.date ?? "–"}</td>
                    <td className="mono small">{m.duration}</td>
                    <td title={m.speakers.join(", ")}>{m.speaker_count}</td>
                    <td className="mono small">{inGraph ? `${m.entities} / ${m.relations}` : "–"}</td>
                    <td className="xsmall nw" title={m.model}>{MODEL_SHORT[m.model] ?? m.model}</td>
                    <td><span className={`chip ${STATUS_CHIP[m.status] ?? "warn"}`}>{m.status}</span></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ margin: 0 }}>
          Row click opens the meeting. Entities counts every entity a meeting's triples touch, so the column sums to more than the
          graph total (shared entities are counted once per meeting).
        </p>
      </section>
    </main>
  );
}
