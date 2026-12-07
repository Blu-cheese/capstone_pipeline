import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type AskMode, type AskResp, type MeetingAnswerMode } from "../api";
import { errorKind, StatePanel } from "../components/Layout";
import { useHealth } from "../components/health";

// Run 3: the badge says what the kept lines came from.
const MODE_BADGE: Record<AskMode, string> = {
  "graph+transcript": "Answered from graph facts + transcript",
  graph: "Answered from graph facts",
  transcript: "Answered from transcript excerpts",
  meta: "From the meeting list (no LLM)",
  refused: "Refused: the graph is read-only",
  none: "No answer",
};
const MODE_TAG: Record<MeetingAnswerMode, string> = {
  "graph+transcript": "graph + transcript",
  graph: "graph",
  transcript: "transcript",
  none: "no match",
};
const STAGE_NAMES: Record<string, string> = { topic: "Topic check", cypher: "Cypher", retrieval: "Transcript search", answer: "Answer" };

function cypherBadge(r: AskResp): string {
  const st = r.stages?.cypher?.status;
  if (!r.cypher && !st) return "Cypher: skipped";
  if (st === "timeout") return "Cypher: timed out";
  if (st === "rejected" || r.cypher?.rejected_write) return "Cypher: write rejected";
  if (st === "error" || r.cypher?.error) return "Cypher: error";
  return `Cypher: ${r.cypher?.row_count ?? 0} rows`;
}

// Recent questions: a per-browser convenience (localStorage), never sent anywhere.
const RECENT_KEY = "meetingkg.recentQuestions";
const RECENT_MAX = 8;
function loadRecent(): string[] {
  try { const v = JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]"); return Array.isArray(v) ? v.slice(0, RECENT_MAX) : []; }
  catch { return []; }
}
function saveRecent(list: string[]) {
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); } catch { /* storage unavailable: keep in state only */ }
}

function citeHref(meeting: string, index: number) {
  return `/meetings/${meeting}?u=${index}`;
}

export function AskPage() {
  const { status, refresh } = useHealth();
  const [params] = useSearchParams();
  const [question, setQuestion] = useState(params.get("q") ?? "");
  const [scope, setScope] = useState(params.get("meeting") ?? "");
  const [mode, setMode] = useState("auto");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AskResp | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [tab, setTab] = useState<"chunks" | "facts">("chunks");
  const [meetingIds, setMeetingIds] = useState<string[]>([]);
  const [feedback, setFeedback] = useState<"yes" | "no" | "error" | null>(null);
  const [recent, setRecent] = useState<string[]>(loadRecent);

  useEffect(() => {
    setQuestion(params.get("q") ?? "");
    setScope(params.get("meeting") ?? "");
  }, [params]);

  // The scope list is every meeting in the live graph.
  useEffect(() => {
    if (status !== "ok") return;
    api.meetings().then((m) => setMeetingIds(m.meetings.map((x) => x.meeting_id))).catch(() => {});
  }, [status]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (question.trim().length < 3) return;
    setLoading(true);
    setError(null);
    api
      .ask(question.trim(), scope ? [scope] : null, mode)
      .then((r) => {
        setResult(r);
        setTab("chunks");
        setFeedback(null);
        const q = question.trim();
        const next = [q, ...recent.filter((x) => x !== q)].slice(0, RECENT_MAX);
        setRecent(next);
        saveRecent(next);
      })
      .catch(setError)
      .finally(() => setLoading(false));
  };

  // Utterances any answer line cites (highlighted in the chunk panel), and the
  // utterances the graph rows were extracted from (why a chunk was attached).
  const cited = useMemo(
    () => new Set(result?.answer.meetings.flatMap((m) => m.lines.map((l) => l.citation.utterance)) ?? []),
    [result],
  );
  const rowSources = useMemo(
    () => new Set(result?.rows.flatMap((r) => r.sources.map((s) => s.utterance)) ?? []),
    [result],
  );

  if ((status === "backend_down" || status === "neo4j_down" || status === "loading") && !result) {
    return <StatePanel kind={status} onRetry={refresh} />;
  }
  const kind = error ? errorKind(error) : null;
  if ((kind === "backend_down" || kind === "neo4j_down") && !result) {
    return <StatePanel kind={kind} onRetry={() => { setError(null); refresh(); }} />;
  }
  const sendFeedback = (useful: boolean) => {
    if (!result) return;
    api.askFeedback({ question: result.question, useful, mode: result.mode, meetings: scope ? [scope] : null,
                      lines_returned: result.answer.lines_returned })
      .then(() => setFeedback(useful ? "yes" : "no"))
      .catch(() => setFeedback("error"));
  };
  const empty = status === "empty";
  const answered = result?.answer.meetings.filter((m) => m.status === "answered") ?? [];
  const noMatch = result?.answer.meetings.filter((m) => m.status === "no_match") ?? [];

  return (
    <main className="page">
      <section className="ask-main">
        {empty && (
          <div className="banner">The graph is empty: no meetings have been processed, so there is nothing to ask about yet.</div>
        )}
        <form className="card pad stack" onSubmit={submit}>
          <label htmlFor="q" className="small" style={{ fontWeight: 600 }}>
            Ask about your meetings
          </label>
          <textarea
            id="q"
            rows={2}
            value={question}
            placeholder="What GPU prices came up across all meetings?"
            onChange={(e) => setQuestion(e.target.value)}
            disabled={empty}
          />
          <div className="row">
            <label htmlFor="scope" className="small muted">Scope</label>
            <select id="scope" value={scope} onChange={(e) => setScope(e.target.value)} disabled={empty}>
              <option value="">All meetings</option>
              {meetingIds.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
            <label htmlFor="mode" className="small muted">Mode (debug)</label>
            <select id="mode" value={mode} onChange={(e) => setMode(e.target.value)} disabled={empty}>
              <option value="auto">Auto</option>
              <option value="graph">Graph only (Cypher)</option>
              <option value="transcript">Transcript only (retrieval)</option>
            </select>
            <button type="submit" className="btn btn-primary" style={{ marginLeft: "auto" }}
                    disabled={empty || loading || question.trim().length < 3}>
              {loading ? "Asking…" : "Ask"}
            </button>
          </div>
        </form>

        {loading && (
          <article className="card pad stack" aria-busy="true">
            <div className="small muted">Searching the graph and the transcripts together, then answering with a citation on every line…</div>
            <div className="progress indeterminate"><div /></div>
          </article>
        )}

        {!loading && kind === "error" && (
          <article className="card pad stack">
            <div className="banner bad">The question could not be answered: {(error as Error).message}</div>
          </article>
        )}

        {!loading && result && (result.route === "refused" || result.route === "off_topic") && (
          <article className="card pad stack answer-article" style={{ padding: 18, gap: 12 }}>
            <div className="badges">
              <span className="badge mode" data-mode={result.mode}>
                {result.route === "off_topic" ? "Outside these meetings" : MODE_BADGE.refused}
              </span>
            </div>
            <div className={`banner ${result.route === "refused" ? "warnbox" : "info"}`} role="status">{result.message}</div>
          </article>
        )}

        {!loading && result && result.route === "meta" && (
          <article className="card pad stack answer-article" style={{ padding: 18, gap: 12 }}>
            <div className="badges"><span className="badge mode" data-mode="meta">{MODE_BADGE.meta}</span></div>
            <h2 style={{ fontSize: 18 }}>About the meetings</h2>
            {result.message && <p className="small muted" style={{ margin: 0 }}>{result.message}</p>}
            {result.answer.meta_lines.map((l, i) => (
              <div key={i} className="answer-line">
                <Link className="mid" to={`/meetings/${l.meeting_id}`}><strong>{l.meeting_id}</strong></Link>
                <span className="txt">{l.text.replace(`${l.meeting_id} `, "").replace(`${l.meeting_id}: `, "")}</span>
              </div>
            ))}
          </article>
        )}

        {!loading && result && !["refused", "off_topic", "meta"].includes(result.route) && (
          <article className="card pad stack answer-article" style={{ padding: 18, gap: 14 }}>
            <div className="badges">
              <span className="badge mono">{cypherBadge(result)}</span>
              <span className="badge mode" data-mode={result.mode}>{MODE_BADGE[result.mode] ?? result.mode}</span>
              <span className="badge">
                {answered.length} of {result.meetings_in_scope.length} meetings matched
              </span>
            </div>
            {result.notices?.length > 0 && (
              <div className="banner warnbox" role="status">
                {result.notices.map((n, i) => <div key={i}>{n}</div>)}
              </div>
            )}
            <h2 style={{ fontSize: 18 }}>Answer by meeting</h2>
            {answered.length === 0 && result.stages?.answer?.status && ["timeout", "error"].includes(result.stages.answer.status) && (
              <div className="banner bad" role="alert">{result.message}</div>
            )}
            {answered.length === 0 && !(result.stages?.answer?.status && ["timeout", "error"].includes(result.stages.answer.status)) && (
              <div className="banner info">
                {result.message ?? `No answer in these meetings: ${result.meetings_in_scope.join(", ")}.`} Nothing is made up:
                every line must cite an utterance about the subject asked, and none did.
              </div>
            )}
            {answered.map((m) => (
              <div key={m.meeting_id} className="answer-meeting">
                {m.lines.map((l, i) => (
                  <div key={i} className="answer-line">
                    <strong className="mid">{i === 0 ? m.meeting_id : ""}</strong>
                    <span className="txt">{l.text}</span>
                    <Link className="cite" to={citeHref(l.citation.meeting_id, l.citation.utterance_index)}
                          title={`"${l.citation.quote}"`}>
                      {l.citation.speaker} · {l.citation.timestamp}
                    </Link>
                    {i === 0 && <span className="mode-tag">{MODE_TAG[m.mode]}</span>}
                  </div>
                ))}
              </div>
            ))}
            {noMatch.length > 0 && (
              <div className="small muted">
                <p style={{ margin: "0 0 4px" }}>
                  No match in <strong>{noMatch.map((m) => m.meeting_id).join(", ")}</strong>. Listed so a silent miss is visible.
                </p>
                <ul style={{ margin: 0, paddingLeft: 18 }}>
                  {noMatch.map((m) => (
                    <li key={m.meeting_id}>
                      {m.meeting_id}: {m.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {(result.answer.lines_dropped_uncited > 0 || (result.answer.lines_dropped_irrelevant ?? 0) > 0) && (
              <p className="xsmall muted" style={{ margin: 0 }}>
                {result.answer.lines_dropped_uncited > 0 && `${result.answer.lines_dropped_uncited} line(s) without a valid citation dropped. `}
                {(result.answer.lines_dropped_irrelevant ?? 0) > 0 &&
                  `${result.answer.lines_dropped_irrelevant} line(s) from meetings whose material is about something else dropped.`}
              </p>
            )}
            {Object.entries(result.stages ?? {}).some(([, st]) => st && st.status !== "ok") && (
              <p className="xsmall muted" style={{ margin: 0 }}>
                {Object.entries(result.stages).filter(([, st]) => st && st.status !== "ok")
                  .map(([k, st]) => `${STAGE_NAMES[k] ?? k}: ${st!.status}`).join(" · ")}
              </p>
            )}
            {result.retrieval_error && <div className="banner bad">Transcript retrieval failed: {result.retrieval_error}</div>}
            <div className="feedback" role="group" aria-label="Was this answer useful?">
              Was this answer useful?
              <button type="button" className={`btn-small ${feedback === "yes" ? "on" : ""}`} disabled={!!feedback && feedback !== "error"}
                      onClick={() => sendFeedback(true)}>Yes</button>
              <button type="button" className={`btn-small ${feedback === "no" ? "on" : ""}`} disabled={!!feedback && feedback !== "error"}
                      onClick={() => sendFeedback(false)}>No</button>
              {feedback === "yes" || feedback === "no"
                ? <span className="saved">Thanks, logged (kept apart from the QA results).</span>
                : feedback === "error" ? <span className="err">Could not log it.</span> : null}
            </div>
            {result.cypher && (
              <details className="cypher">
                <summary>
                  Generated Cypher ({result.cypher.attempts.length} attempt{result.cypher.attempts.length === 1 ? "" : "s"},
                  {" "}{result.cypher.row_count} rows{result.cypher.truncated ? ", truncated" : ""})
                </summary>
                <div className="stack">
                  {result.cypher.attempts.map((a, i) => (
                    <div key={i} className="stack" style={{ gap: 4 }}>
                      <span className="xsmall muted">
                        Attempt {i + 1}: {a.outcome === "rows" ? `${a.rows} rows` : a.outcome === "zero_rows" ? "0 rows, broadened"
                          : a.outcome === "rejected_write" ? "write clause, rejected before running" : `error, repaired: ${a.error?.slice(0, 160)}`}
                      </span>
                      <pre>{a.cypher}</pre>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </article>
        )}

        {!loading && !result && !error && !empty && (
          <article className="card pad small muted">
            Ask a question about the meetings. The graph (Cypher) and the transcripts are searched together; each meeting is
            answered only if its material is about what you asked, and every line cites a speaker and time. Questions about the
            meetings themselves (how many, who attended, dates, lengths) are answered from the meeting list.
          </article>
        )}
      </section>

      <aside className="card ask-side">
        <div className="tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === "chunks"} className={`tab ${tab === "chunks" ? "active" : ""}`}
                  onClick={() => setTab("chunks")}>
            Source chunks ({result?.chunks.length ?? 0})
          </button>
          <button type="button" role="tab" aria-selected={tab === "facts"} className={`tab ${tab === "facts" ? "active" : ""}`}
                  onClick={() => setTab("facts")}>
            Graph facts ({result?.rows.length ?? 0})
          </button>
        </div>
        {!result && <div className="pad small muted">Sources for the answer appear here.</div>}
        {result && tab === "chunks" && (
          <div className="side-scroll">
            {result.chunks.length === 0 && <div className="pad small muted">No transcript chunks were used.</div>}
            {result.chunks.map((c) => {
              const cu = c.utterances.filter((u) => cited.has(u.utterance) || rowSources.has(u.utterance));
              const shown = cu.length ? cu : c.utterances.slice(0, 2);
              return (
                <div key={c.chunk_id} className="chunk">
                  <div className="row xsmall" style={{ gap: 8 }}>
                    <Link to={`/meetings/${c.meeting_id}?chunk=${encodeURIComponent(c.chunk_id)}`} style={{ fontWeight: 600 }}>
                      {c.meeting_id}
                    </Link>
                    <span className="mono muted">{c.start_ts}–{c.end_ts}</span>
                    <span className="mono muted" style={{ marginLeft: "auto" }}>
                      {c.similarity !== null ? `sim ${c.similarity.toFixed(2)}` : "cited by graph"}
                    </span>
                  </div>
                  <div className="small" style={{ fontWeight: 600 }}>{c.speakers.join(", ")}</div>
                  {shown.map((u) => (
                    <div key={u.utterance} className={`utt ${cited.has(u.utterance) ? "cited" : ""}`}>
                      <span className="mono muted xsmall">{u.timestamp}</span> <strong>{u.speaker}:</strong> {u.text}
                    </div>
                  ))}
                  {c.linked_entities.length > 0 && (
                    <div className="row" style={{ gap: 6 }}>
                      {c.linked_entities.slice(0, 3).map((n) => (
                        <Link key={n} className="tag" to={`/graph?entity=${encodeURIComponent(n)}`}>linked: {n}</Link>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
        {result && tab === "facts" && (
          <div className="side-scroll">
            {result.rows.length === 0 && <div className="pad small muted">Cypher returned no rows.</div>}
            {result.rows.map((r) => (
              <div key={r.row_id} className="chunk">
                <div className="small">
                  {Object.values(r.values).map((v) => String(v)).join(" · ")}
                </div>
                {r.sources[0] ? (
                  <Link className="cite" to={citeHref(r.sources[0].meeting_id, r.sources[0].utterance_index)}>
                    {r.sources[0].meeting_id} · {r.sources[0].speaker} · {r.sources[0].timestamp}
                  </Link>
                ) : (
                  <span className="xsmall muted">source utterance unknown</span>
                )}
              </div>
            ))}
          </div>
        )}
        <div className="card-foot">Each answer line cites one utterance (meeting · speaker · timestamp).</div>
        {recent.length > 0 && (
          <div className="stack" style={{ gap: 6, padding: "12px 16px", borderTop: "1px solid var(--border)" }}>
            <div className="row">
              <h3 className="grow">Recent questions</h3>
              <button type="button" className="linkish xsmall" onClick={() => { setRecent([]); saveRecent([]); }}>clear</button>
            </div>
            {recent.map((q) => (
              <button key={q} type="button" className="linkish small" onClick={() => setQuestion(q)}>{q}</button>
            ))}
          </div>
        )}
      </aside>
    </main>
  );
}
