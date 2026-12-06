import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, ApiError, FROZEN_MEETINGS as FROZEN, type LabelOptions, type MeetingDetail, type Triple } from "../api";
import { errorKind, StatePanel } from "../components/Layout";
import { useHealth } from "../components/health";

const ANNOTATOR_KEY = "meetingkg.annotator";

function loadAnnotator(): string {
  try { return localStorage.getItem(ANNOTATOR_KEY) ?? ""; } catch { return ""; }
}
function saveAnnotator(v: string) {
  try { localStorage.setItem(ANNOTATOR_KEY, v); } catch { /* storage unavailable: keep it in state only */ }
}

export function MeetingPage() {
  const { id = "" } = useParams();
  const [params] = useSearchParams();
  const { status, refresh } = useHealth();
  const [data, setData] = useState<MeetingDetail | null>(null);
  const [options, setOptions] = useState<LabelOptions | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [selected, setSelected] = useState<string | null>(null);              // triple id
  const [chunkFilter, setChunkFilter] = useState<string | null>(params.get("chunk"));
  const [focusUtt, setFocusUtt] = useState<number | null>(params.get("u") ? Number(params.get("u")) : null);
  const [relation, setRelation] = useState("");
  const [sampleOnly, setSampleOnly] = useState(false);
  const [annotator, setAnnotator] = useState(loadAnnotator);
  const [errorTypes, setErrorTypes] = useState<Record<string, string>>({});
  const [notice, setNotice] = useState<Record<string, { ok: boolean; text: string }>>({});
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  // Clicking a turn also moves the audio to it (when this meeting has audio).
  const seek = (seconds: number) => {
    const a = audioRef.current;
    if (a) { a.currentTime = Math.max(0, seconds - 0.3); }
  };
  const triRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (status !== "ok" && status !== "empty") return;
    setError(null);
    setData(null);
    Promise.all([api.meeting(id), api.labelOptions()])
      .then(([d, o]) => { setData(d); setOptions(o); })
      .catch(setError);
  }, [status, id]);

  // Coming from an Ask citation (?u=) or a chunk link (?chunk=).
  useEffect(() => {
    if (!data) return;
    const u = params.get("u");
    if (u !== null) {
      const idx = Number(u);
      setFocusUtt(idx);
      const t = data.triples.find((x) => x.utterance_index === idx);
      setSelected(t ? t.triple_id : null);
      if (!t) setChunkFilter(data.utterances[idx]?.chunk_ids[0] ?? null);
    }
    if (params.get("chunk")) setChunkFilter(params.get("chunk"));
  }, [data, params]);

  const sel = data?.triples.find((t) => t.triple_id === selected) ?? null;
  const hlChunk = sel?.chunk_ids[0] ?? chunkFilter;
  const chunk = data?.chunks.find((c) => c.chunk_id === hlChunk) ?? null;
  const srcUtt = sel?.utterance_index ?? focusUtt;

  // Keep the source utterance in view inside the transcript panel.
  useEffect(() => {
    const box = scrollRef.current;
    if (!box || srcUtt === null || srcUtt === undefined) return;
    const el = box.querySelector<HTMLElement>(`[data-utt="${srcUtt}"]`);
    if (el) box.scrollTop = el.offsetTop - box.offsetTop - box.clientHeight / 2 + el.clientHeight / 2;
  }, [srcUtt, data]);

  // ...and the selected triple in view inside the triples panel.
  useEffect(() => {
    const box = triRef.current;
    if (!box || !selected) return;
    const el = box.querySelector<HTMLElement>(`[data-tri="${selected}"]`);
    if (el && (el.offsetTop - box.offsetTop < box.scrollTop || el.offsetTop - box.offsetTop > box.scrollTop + box.clientHeight - 60)) {
      box.scrollTop = el.offsetTop - box.offsetTop - 12;
    }
  }, [selected, data]);

  const relations = useMemo(() => [...new Set(data?.triples.map((t) => t.relation) ?? [])].sort(), [data]);
  const triples = (data?.triples ?? []).filter(
    (t) => (!relation || t.relation === relation) && (!sampleOnly || t.in_sample)
      && (!chunkFilter || t.chunk_ids.includes(chunkFilter)),
  );

  if ((status === "backend_down" || status === "neo4j_down" || status === "loading") && !data) {
    return <StatePanel kind={status} onRetry={refresh} />;
  }
  const kind = error && !data ? errorKind(error) : null;
  if (kind) {
    const notFound = error instanceof ApiError && error.status === 404;
    return <StatePanel kind={kind} onRetry={() => { setError(null); refresh(); }}
                       detail={notFound ? `There is no meeting called ${id}.` : (error as Error).message} />;
  }
  if (!data) {
    return <main className="page"><section className="card state-panel"><h1>Loading {id}…</h1></section></main>;
  }

  const labellable = data.labellable !== false;
  const label = (t: Triple, judgement: string) => {
    if (!labellable) return;
    if (!annotator.trim()) {
      setNotice({ ...notice, [t.triple_id]: { ok: false, text: "Enter your name (annotator) above first." } });
      return;
    }
    const et = judgement === "correct" ? null : errorTypes[t.triple_id] || null;
    api
      .addLabel({ triple_id: t.triple_id, judgement, annotator: annotator.trim(), error_type: et })
      .then((rec) => {
        const mine = { annotator: annotator.trim(), judgement: rec.judgement, error_type: rec.error_type, timestamp: rec.timestamp };
        setData({
          ...data,
          triples: data.triples.map((x) => x.triple_id !== t.triple_id ? x
            : { ...x, labels: [...x.labels.filter((l) => l.annotator !== mine.annotator), mine] }),
          stats: { ...data.stats, reviewed_sample_triples: data.stats.reviewed_sample_triples
            + (t.in_sample && !t.labels.length ? 1 : 0) },
        });
        setNotice({ ...notice, [t.triple_id]: { ok: true, text: `Saved: ${judgement}${et ? ` (${et.replace(/_/g, " ")})` : ""}` } });
      })
      .catch((e) => setNotice({ ...notice, [t.triple_id]: { ok: false, text: (e as Error).message } }));
  };
  const typeLabel = (idOrNull: string | null) =>
    options?.error_types.find((e) => e.id === idOrNull)?.label.split(" (")[0] ?? idOrNull;

  return (
    <main className="page column" style={{ gap: 18 }}>
      <div className="row" style={{ alignItems: "flex-end", gap: 12 }}>
        <div className="grow stack" style={{ gap: 4 }}>
          <Link to="/" className="small">← All meetings</Link>
          <h1 style={{ fontSize: 24 }}>{data.meeting_id}</h1>
          <div className="small muted">
            {data.date ?? "no date"} · {data.duration} · {data.speakers.length} speakers ({data.speakers.join(", ")}) ·{" "}
            <span className="mono">{data.model || "unknown model"}</span>
            {data.source === "folder" && <span className="chip accent" style={{ marginLeft: 8 }}>{FROZEN.includes(data.meeting_id) ? "Reprocessed" : "Uploaded"}</span>}
          </div>
        </div>
        <Link className="btn btn-secondary" to={`/graph?meetings=${data.meeting_id}`}>Open in graph</Link>
        <Link className="btn btn-primary" to={`/ask?meeting=${data.meeting_id}`}>Ask about this meeting</Link>
      </div>

      {status === "empty" && <div className="banner">The graph is empty: this transcript is on disk, but its triples are not in Neo4j.</div>}
      {data.has_audio && (
        <section className="card pad row" style={{ gap: 12 }} aria-label="Meeting audio">
          <span className="small" style={{ fontWeight: 600 }}>Audio</span>
          <audio ref={audioRef} controls preload="metadata" src={api.audioUrl(data.meeting_id)} style={{ flex: "1 1 320px" }} />
          <span className="xsmall muted">Click a turn in the transcript to play from there.</span>
        </section>
      )}
      {options?.demo_mode && (
        <div className="banner warnbox" role="status">
          Demo mode: clicks go to the demo labels file. The 30 measured labels are locked.
        </div>
      )}

      <div className="stats">
        <div className="card stat"><div className="k">Speaker turns</div><div className="v">{data.stats.speaker_turns}</div></div>
        <div className="card stat"><div className="k">Triples extracted</div><div className="v">{data.stats.triples}</div></div>
        <div className="card stat">
          <div className="k">New / merged entities</div>
          <div className="v">{data.stats.new_entities} / {data.stats.merged_entities}</div>
          <div className="s">first seen here / already in the graph</div>
        </div>
        <div className="card stat">
          <div className="k">Reviewed triples</div>
          <div className="v">{data.stats.reviewed_sample_triples} of {data.stats.sample_triples}</div>
          <div className="s">labelling-sample triples in this meeting</div>
        </div>
      </div>

      <div className="row" style={{ alignItems: "flex-start", gap: 18 }}>
        <section className="card panel">
          <div className="card-head"><h2 className="grow">Transcript</h2>
            <span className="xsmall muted">{data.utterances.length} turns · {data.chunks.length} extraction windows</span>
          </div>
          <div className="chunk-strip">
            <span className="xsmall muted">Windows:</span>
            {data.chunks.map((c) => (
              <button key={c.chunk_id} type="button" title={`${c.start_ts}–${c.end_ts} · ${c.triple_ids.length} triples`}
                      className={`chunk-chip ${hlChunk === c.chunk_id ? "on" : ""}`}
                      onClick={() => { setSelected(null); setFocusUtt(c.utterance_start); setChunkFilter(chunkFilter === c.chunk_id ? null : c.chunk_id); }}>
                w{String(c.window_index).padStart(2, "0")}
              </button>
            ))}
            {chunkFilter && (
              <button type="button" className="linkish xsmall" onClick={() => { setChunkFilter(null); setSelected(null); }}>clear</button>
            )}
          </div>
          <div className="scroll" ref={scrollRef}>
            {data.utterances.map((u) => {
              const inChunk = chunk ? u.index >= chunk.utterance_start && u.index < chunk.utterance_end : false;
              return (
                <div key={u.index} data-utt={u.index}
                     className={`turn ${inChunk ? "hl" : ""} ${srcUtt === u.index ? "src" : ""}`}
                     onClick={() => { setSelected(null); setFocusUtt(u.index); setChunkFilter(u.chunk_ids[0] ?? null); seek(u.start); }}>
                  <div className="ts">{u.timestamp}</div>
                  <div className="stack grow" style={{ gap: 2 }}>
                    <div className="who">{u.speaker}</div>
                    <div className="say">{u.text}</div>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="card-foot">
            Highlighted rows = the extraction window (chunk) behind the selected triple; the marked row is its source utterance.
            Click a window or a turn to filter the triples to that window.
          </div>
        </section>

        <section className="card panel">
          <div className="card-head">
            <h2 className="grow">Extracted triples</h2>
            <label htmlFor="rel" className="small muted">Relation</label>
            <select id="rel" value={relation} onChange={(e) => setRelation(e.target.value)} style={{ height: 36 }}>
              <option value="">All types</option>
              {relations.map((r) => <option key={r} value={r}>{r}</option>)}
            </select>
          </div>
          <div className="row" style={{ padding: "10px 16px", borderBottom: "1px solid var(--line)" }}>
            <label htmlFor="annotator" className="small muted">Annotator</label>
            <input id="annotator" type="text" placeholder="Your name" value={annotator} style={{ height: 34, width: 160 }}
                   onChange={(e) => { setAnnotator(e.target.value); saveAnnotator(e.target.value); }} />
            <label className="cb small" style={{ marginLeft: "auto" }}>
              <input type="checkbox" checked={sampleOnly} onChange={(e) => setSampleOnly(e.target.checked)} />
              Sample only ({data.stats.sample_triples})
            </label>
          </div>
          <div className="xsmall muted" style={{ padding: "8px 16px", borderBottom: "1px solid var(--line)" }}>
            Showing {triples.length} of {data.triples.length}{chunkFilter ? ` · window ${chunkFilter.split(":")[1]}` : ""}
          </div>
          <div className="scroll" ref={triRef}>
            {triples.map((t) => (
              <div key={t.triple_id} data-tri={t.triple_id} className={`tri ${selected === t.triple_id ? "sel" : ""}`}
                   onClick={() => { setSelected(t.triple_id); setFocusUtt(t.utterance_index); }}>
                <div className="row" style={{ gap: 8, fontSize: 14 }}>
                  <span className="ent">{t.subject}</span>
                  <span className="rel">— {t.relation} →</span>
                  <span className="ent">{t.object}</span>
                  {t.in_sample && <span className="chip accent" title="In the fixed 30-triple labelling sample">In sample</span>}
                </div>
                <div className="meta">
                  <span className="grow">from {t.timestamp} · {t.speaker} · {t.chunk_ids.map((c) => c.split(":")[1]).join(", ")}</span>
                </div>
                {t.labels.length > 0 && (
                  <div className="xsmall muted">
                    Labelled: {t.labels.map((l) => `${l.annotator}: ${l.judgement}${l.error_type ? ` (${typeLabel(l.error_type)})` : ""}`).join(" · ")}
                  </div>
                )}
                <div className="actions" onClick={(e) => e.stopPropagation()}
                     title={labellable ? undefined : "Labels apply to the 5 measured meetings only"}>
                  <button type="button" className="btn-small" disabled={!labellable} onClick={() => label(t, "correct")}>Correct</button>
                  <button type="button" className="btn-small" disabled={!labellable} onClick={() => label(t, "wrong")}>Wrong</button>
                  <button type="button" className="btn-small" disabled={!labellable} onClick={() => label(t, "unsure")}>Unsure</button>
                  <select aria-label="Error type" disabled={!labellable} value={errorTypes[t.triple_id] ?? ""} style={{ width: 190 }}
                          onChange={(e) => setErrorTypes({ ...errorTypes, [t.triple_id]: e.target.value })}>
                    <option value="">Error type (optional)</option>
                    {options?.error_types.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
                  </select>
                  {notice[t.triple_id] && (
                    <span className={notice[t.triple_id].ok ? "saved" : "err"}>{notice[t.triple_id].text}</span>
                  )}
                </div>
              </div>
            ))}
            {triples.length === 0 && <div className="pad small muted">No triples match these filters.</div>}
          </div>
          <div className="card-foot">
            {!labellable && <strong>Labelling is off for this meeting: labels apply to the 5 measured meetings only. </strong>}
            Correct / Wrong / Unsure builds the hand-labelled sample for pipeline precision. Sample triples are marked; labels on
            other triples are stored but excluded from the metric. Pick an error type before Wrong or Unsure.
          </div>
        </section>
      </div>
    </main>
  );
}
