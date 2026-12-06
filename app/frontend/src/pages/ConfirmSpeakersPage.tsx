import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, ApiError, NOT_ATTENDEE, type Job } from "../api";
import { errorKind, StatePanel } from "../components/Layout";
import { useHealth } from "../components/health";

const SOURCE_TEXT: Record<string, string> = {
  model: "Proposed by the model from the transcript",
  elimination: "Proposed by elimination: the only attendee left for the only voice left",
};

const WARNING_TITLE: Record<string, string> = {
  named_after_addressee: "Named after someone they address",
  named_by_elimination: "Named by elimination",
};

// One card per diarized voice. A person picks who each voice is; nothing is
// extracted until they confirm (TRACK_A_UI_FINAL.md decision 4).
export function ConfirmSpeakersPage() {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const { status, refresh } = useHealth();
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [choice, setChoice] = useState<Record<string, string>>({});
  const [submitErr, setSubmitErr] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  useEffect(() => {
    if (status !== "ok" && status !== "empty") return;
    api.job(id).then((j) => {
      setJob(j);
      setChoice(Object.fromEntries(j.speakers.map((s) => [s.label, j.confirmed?.[s.label] ?? s.proposed ?? NOT_ATTENDEE])));
    }).catch(setError);
  }, [status, id]);

  const twice = useMemo(() => {
    const used = Object.values(choice).filter((v) => v !== NOT_ATTENDEE);
    return new Set(used.filter((v, i) => used.indexOf(v) !== i));
  }, [choice]);

  if ((status === "backend_down" || status === "neo4j_down" || status === "loading") && !job) {
    return <StatePanel kind={status} onRetry={refresh} />;
  }
  if (error && !job) {
    const notFound = error instanceof ApiError && error.status === 404;
    return <StatePanel kind={errorKind(error)} onRetry={() => { setError(null); refresh(); }}
                       detail={notFound ? `There is no job ${id}.` : (error as Error).message} />;
  }
  if (!job) return <main className="page"><section className="card state-panel"><h1>Loading the speakers…</h1></section></main>;

  const waiting = job.status === "waiting";
  const mapped = Object.values(choice).filter((v) => v !== NOT_ATTENDEE).length;
  const general = job.stages.confirm_speakers.warnings.filter((w) => !w.label);

  const confirm = () => {
    setSubmitErr(null);
    setSending(true);
    api.confirmSpeakers(job.job_id, choice)
      .then(() => navigate("/"))
      .catch((e) => setSubmitErr((e as Error).message))
      .finally(() => setSending(false));
  };
  const cancel = () => {
    api.cancelJob(job.job_id).then(() => navigate("/")).catch((e) => setSubmitErr((e as Error).message));
  };

  return (
    <main className="page column" style={{ gap: 18 }}>
      <div className="row" style={{ alignItems: "flex-end" }}>
        <div className="grow stack" style={{ gap: 4 }}>
          <Link to="/" className="small">← Meetings</Link>
          <h1 style={{ fontSize: 24 }}>Confirm speakers: {job.meeting_id}</h1>
          <div className="small muted">
            {job.speakers.length} voices from diarization · attendees: {job.attendees.join(", ")} · {job.filename}
          </div>
        </div>
      </div>

      {!waiting && (
        <div className="banner info">
          This job is {job.status}{job.confirmed ? "; the speakers were confirmed" : ""}. <Link to="/">Back to the tracker</Link>
        </div>
      )}
      {waiting && (
        <div className="banner info">
          The job is paused. Check who each voice is, then confirm: extraction starts only after you do. Each attendee can be one voice at most.
        </div>
      )}
      {general.map((w, i) => <div key={i} className="banner warnbox">{w.message}</div>)}

      <div className="voices">
        {job.speakers.map((s) => {
          const v = choice[s.label] ?? NOT_ATTENDEE;
          const clash = v !== NOT_ATTENDEE && twice.has(v);
          return (
            <section key={s.label} className="card voice" aria-label={`Voice ${s.label}`}>
              <div className="row">
                <h2 className="mono grow">{s.label}</h2>
                <span className="chip">{s.turns} turns</span>
              </div>
              {s.samples.map((x, i) => (
                <div key={i} className="sample"><span className="mono xsmall muted">{x.timestamp}</span> {x.text}</div>
              ))}
              {s.warnings.map((w, i) => (
                <div key={i} className="banner warnbox small">
                  <strong>{WARNING_TITLE[w.kind] ?? "Check this"}.</strong> {w.message}
                  {w.evidence?.[0] && <div className="xsmall" style={{ marginTop: 4 }}>“{w.evidence[0].text}”</div>}
                </div>
              ))}
              <label className="field">
                Who is this?
                <select value={v} disabled={!waiting} onChange={(e) => setChoice({ ...choice, [s.label]: e.target.value })}
                        style={clash ? { borderColor: "var(--err-text)" } : undefined}>
                  {job.attendees.map((a) => <option key={a} value={a}>{a}</option>)}
                  <option value={NOT_ATTENDEE}>Not an attendee</option>
                </select>
              </label>
              {clash && <div className="err">{v} is chosen for another voice too.</div>}
              <div className="src">
                {s.proposed ? `${SOURCE_TEXT[s.source ?? "model"]}: ${s.proposed}` : "No name proposed for this voice"}
              </div>
            </section>
          );
        })}
      </div>

      {submitErr && <div className="banner errbox" role="alert">{submitErr}</div>}
      {waiting && (
        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button type="button" className="btn btn-secondary" onClick={cancel}>Cancel job</button>
          <button type="button" className="btn btn-primary" disabled={sending || twice.size > 0 || mapped === 0} onClick={confirm}>
            {sending ? "Confirming…" : "Confirm and extract"}
          </button>
        </div>
      )}
    </main>
  );
}
