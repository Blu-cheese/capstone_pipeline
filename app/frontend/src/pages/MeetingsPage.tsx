import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type MeetingsResp } from "../api";
import { errorKind, StatePanel } from "../components/Layout";
import { useHealth } from "../components/health";

const STAGE_NAMES: Record<string, string> = {
  diarize: "Diarize and transcribe",
  parse: "Parse speaker turns",
  extract: "Extract triples",
  resolve: "Resolve entities",
  write: "Write to graph + index chunks",
};

export function MeetingsPage() {
  const { status, refresh } = useHealth();
  const navigate = useNavigate();
  const [data, setData] = useState<MeetingsResp | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [search, setSearch] = useState("");

  useEffect(() => {
    if (status !== "ok" && status !== "empty") return;
    setError(null);
    api.meetings().then(setData).catch(setError);
  }, [status]);

  if (status === "backend_down" || status === "neo4j_down" || status === "loading") {
    return <StatePanel kind={status} onRetry={refresh} />;
  }
  const kind = error ? errorKind(error) : null;
  if (kind) return <StatePanel kind={kind} onRetry={() => { setError(null); refresh(); }} detail={(error as Error).message} />;

  const q = search.trim().toLowerCase();
  const rows = (data?.meetings ?? []).filter(
    (m) => !q || m.meeting_id.includes(q) || (m.date ?? "").includes(q) || m.speakers.some((s) => s.toLowerCase().includes(q)),
  );
  const p = data?.pipeline;
  const done = p?.stages.filter((s) => s.status === "done").length ?? 0;
  const checksPassed = p?.parse_checks.every((c) => c.passed);

  return (
    <main className="page" style={{ gap: 24 }}>
      <section className="add-col">
        <h1>Add a meeting</h1>
        <div className="dropzone" aria-disabled="true">
          <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#5E5E5A" strokeWidth="1.6" aria-hidden="true">
            <path d="M12 3v12M7 8l5-5 5 5M4 17v3h16v-3" />
          </svg>
          <span style={{ fontWeight: 500, color: "var(--text)" }}>Upload is not enabled in this build</span>
          <span className="small">The demo covers the 5 processed meetings. New meetings are processed from the command line (pipeline.py); see docs/DEMO.md.</span>
        </div>
        <div className="card pad stack" style={{ gap: 14 }}>
          <label className="field">
            Meeting name
            <input type="text" placeholder="meeting_006" disabled />
          </label>
          <label className="field">
            Extraction model
            <select disabled value="gemini">
              <option value="gemini">Gemini 2.5 Flash-Lite (schema-constrained)</option>
            </select>
          </label>
          <button type="button" className="btn btn-primary" disabled>Process meeting</button>
        </div>
        {p && (
          <div className="card pad stack" style={{ gap: 12 }}>
            <div className="row" style={{ justifyContent: "space-between", alignItems: "baseline" }}>
              <h2>{p.label}</h2>
              <span className="mono xsmall muted">step {done} of {p.stages.length}</span>
            </div>
            <ol className="stages">
              {p.stages.map((s) => (
                <li key={s.stage}>
                  <span className={`sdot ${s.status}`} />
                  {STAGE_NAMES[s.stage] ?? s.stage}
                  <span className="sdetail">{s.status} · {s.detail}</span>
                </li>
              ))}
            </ol>
            <div className="progress"><div style={{ width: `${(100 * done) / p.stages.length}%` }} /></div>
            <div className={`warning-slot ${p.warnings.length ? "bad" : ""}`} role="status">
              {p.warnings.length
                ? p.warnings.map((w) => <div key={w}>{w}</div>)
                : checksPassed
                  ? `Parse checks passed on all ${p.parse_checks.length} transcripts: at least 2 speakers, 90%+ of lines parsed into speaker turns, no merged turns.`
                  : "Parse checks have not run."}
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
        {status === "empty" && <div className="banner">The graph is empty: these transcripts are on disk but not in Neo4j.</div>}
        <div className="stats">
          <div className="card stat"><div className="k">Meetings</div><div className="v">{data?.summary.meetings ?? "–"}</div></div>
          <div className="card stat"><div className="k">Entities</div><div className="v">{data?.summary.entities ?? "–"}</div></div>
          <div className="card stat"><div className="k">Relations</div><div className="v">{data?.summary.relations ?? "–"}</div></div>
          <div className="card stat"><div className="k">Speakers</div><div className="v">{data?.summary.speakers ?? "–"}</div></div>
        </div>
        <div className="card" style={{ overflowX: "auto" }}>
          <table className="data">
            <thead>
              <tr>
                <th>Meeting</th><th>Date</th><th>Length</th><th>Speakers</th><th>Entities / relations</th><th>Status</th>
              </tr>
            </thead>
            <tbody>
              {!data && (
                <tr><td colSpan={6}>Loading meetings…</td></tr>
              )}
              {data && rows.length === 0 && (
                <tr><td colSpan={6}>No meetings match “{search}”.</td></tr>
              )}
              {rows.map((m) => (
                <tr key={m.meeting_id} className="click" onClick={() => navigate(`/meetings/${m.meeting_id}`)}>
                  <td>
                    <a href={`/meetings/${m.meeting_id}`} style={{ fontWeight: 500 }}
                       onClick={(e) => { e.preventDefault(); navigate(`/meetings/${m.meeting_id}`); }}>
                      {m.meeting_id}
                    </a>
                  </td>
                  <td>{m.date ?? "–"}</td>
                  <td className="mono small">{m.duration}</td>
                  <td title={m.speakers.join(", ")}>{m.speaker_count}</td>
                  <td className="mono small">{m.entities} / {m.relations}</td>
                  <td><span className={`chip ${m.status === "In graph" ? "" : "warn"}`}>{m.status}</span></td>
                </tr>
              ))}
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
