import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import cytoscape, { type Core } from "cytoscape";
import { api, type EntityResp, type GraphResp } from "../api";
import { errorKind, StatePanel } from "../components/Layout";
import { useHealth } from "../components/health";

// Shape = entity type (wireframe footer). Same mapping for the canvas and the legend.
const SHAPES: Record<string, cytoscape.Css.NodeShape> = {
  PERSON: "ellipse", TOPIC: "round-rectangle", COURSE: "hexagon", RESOURCE: "diamond", PROJECT: "rectangle",
  DEADLINE: "triangle", EVENT: "star", POLICY: "pentagon", COMMITTEE: "octagon", DEPARTMENT: "rhomboid",
};
const LABEL_MIN_DEGREE = 5;

function Glyph({ shape }: { shape: string }) {
  const p: Record<string, string> = {
    hexagon: "4,1 10,1 13,7 10,13 4,13 1,7", diamond: "7,1 13,7 7,13 1,7", triangle: "7,1 13,13 1,13",
    star: "7,1 8.8,5.2 13,5.4 9.7,8.2 10.8,12.6 7,10.2 3.2,12.6 4.3,8.2 1,5.4 5.2,5.2",
    pentagon: "7,1 13,5.6 10.7,13 3.3,13 1,5.6", octagon: "4.5,1 9.5,1 13,4.5 13,9.5 9.5,13 4.5,13 1,9.5 1,4.5",
    rhomboid: "4,2 13,2 10,12 1,12",
  };
  const common = { fill: shape === "ellipse" ? "#E3E3DF" : "#fff", stroke: "#1F1F1E", strokeWidth: 1.2 };
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      {shape === "ellipse" && <circle cx="7" cy="7" r="6" {...common} />}
      {shape === "round-rectangle" && <rect x="1" y="2.5" width="12" height="9" rx="3" {...common} />}
      {shape === "rectangle" && <rect x="1" y="2.5" width="12" height="9" {...common} />}
      {p[shape] && <polygon points={p[shape]} {...common} />}
    </svg>
  );
}

export function GraphPage() {
  const { status, refresh } = useHealth();
  const [params, setParams] = useSearchParams();
  // null = every meeting in the live graph (the list comes from the backend).
  const [meetings, setMeetings] = useState<string[] | null>(() => {
    const m = params.get("meetings");
    return m ? m.split(",").filter(Boolean) : null;
  });
  const [available, setAvailable] = useState<string[]>([]);
  const [types, setTypes] = useState<string[] | null>(null);           // null = all types
  const [hideDiscussed, setHideDiscussed] = useState(true);
  const [data, setData] = useState<GraphResp | null>(null);
  const [allTypes, setAllTypes] = useState<string[]>([]);
  const [error, setError] = useState<unknown>(null);
  const [selected, setSelected] = useState<string | null>(params.get("entity"));
  const [entity, setEntity] = useState<EntityResp | null>(null);
  const [entityMissing, setEntityMissing] = useState(false);
  const [showChunks, setShowChunks] = useState(false);
  const [find, setFind] = useState("");
  const cyRef = useRef<Core | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);

  // Fetch the graph whenever a filter changes.
  useEffect(() => {
    if (status !== "ok" && status !== "empty") return;
    if (meetings && !meetings.length) { setData(null); return; }
    setError(null);
    api
      .graph({ meetings: meetings ?? undefined, types: types ?? undefined, hideDiscussed })
      .then((g) => {
        setData(g);
        if (!allTypes.length) setAllTypes(g.available.types);
        setAvailable(g.available.meetings);
      })
      .catch(setError);
  }, [status, meetings, types, hideDiscussed]); // eslint-disable-line react-hooks/exhaustive-deps

  // Build the Cytoscape view for the current data.
  useEffect(() => {
    if (!boxRef.current || !data || !data.nodes.length) return;
    const maxDeg = Math.max(...data.nodes.map((n) => n.degree), 2);
    const cy = cytoscape({
      container: boxRef.current,
      elements: [
        ...data.nodes.map((n) => ({
          data: { id: n.id, name: n.name, type: n.type, degree: n.degree,
                  label: n.degree >= LABEL_MIN_DEGREE ? n.name : "" },
        })),
        ...data.edges.map((e) => ({ data: { id: e.id, source: e.source, target: e.target, relation: e.relation } })),
      ],
      style: [
        { selector: "node", style: {
          "background-color": "#ffffff", "border-width": 1.5, "border-color": "#1F1F1E",
          width: `mapData(degree, 1, ${maxDeg}, 12, 46)`, height: `mapData(degree, 1, ${maxDeg}, 12, 46)`,
          label: "data(label)", "font-family": "IBM Plex Sans", "font-size": 10, color: "#1F1F1E",
          "text-valign": "bottom", "text-margin-y": 4, "text-wrap": "ellipsis", "text-max-width": "110px",
        } },
        ...Object.entries(SHAPES).map(([t, s]) => ({ selector: `node[type = "${t}"]`, style: { shape: s } })),
        { selector: 'node[type = "PERSON"]', style: { "background-color": "#E3E3DF" } },
        { selector: "edge", style: {
          width: 1, "line-color": "#C9C9C4", "curve-style": "bezier", "target-arrow-shape": "triangle",
          "target-arrow-color": "#C9C9C4", "arrow-scale": 0.6,
        } },
        { selector: "node.nb", style: { label: "data(name)" } },
        { selector: "edge.hl", style: {
          width: 1.8, "line-color": "#5E5E5A", "target-arrow-color": "#5E5E5A", label: "data(relation)",
          "font-family": "IBM Plex Mono", "font-size": 9, color: "#5E5E5A", "text-rotation": "autorotate",
          "text-background-color": "#FAFAF8", "text-background-opacity": 1, "text-background-padding": "1px",
        } },
        { selector: "node:selected", style: {
          "border-color": "#2F5BD3", "border-width": 3, "background-color": "#E8EEFC", label: "data(name)", "font-weight": 600,
        } },
      ],
      layout: { name: "cose", animate: false, randomize: true, padding: 24, nodeRepulsion: () => 9000,
                idealEdgeLength: () => 55, gravity: 0.3, numIter: 1500 } as cytoscape.LayoutOptions,
      wheelSensitivity: 0.3,
      minZoom: 0.15,
      maxZoom: 4,
    });
    cy.on("tap", "node", (e) => setSelected(e.target.id()));
    cy.on("tap", (e) => { if (e.target === cy) setSelected(null); });
    cyRef.current = cy;
    return () => { cy.destroy(); cyRef.current = null; };
  }, [data]);

  // Reflect the selection on the canvas and load the entity panel.
  useEffect(() => {
    const cy = cyRef.current;
    if (cy) {
      cy.elements().removeClass("hl nb");
      cy.$(":selected").unselect();
      if (selected) {
        const n = cy.getElementById(selected);
        if (n.nonempty()) {
          n.select();
          n.connectedEdges().addClass("hl");
          n.neighborhood("node").addClass("nb");
          // Zoom to the entity and its neighbours (readable labels), not the whole graph.
          cy.fit(n.closedNeighborhood(), 70);
          if (cy.zoom() > 1.8) cy.zoom({ level: 1.8, renderedPosition: n.renderedPosition() });
          cy.center(n);
        }
      }
    }
    setShowChunks(false);
    setEntityMissing(false);
    if (!selected) { setEntity(null); return; }
    api.entity(selected).then(setEntity).catch(() => { setEntity(null); setEntityMissing(true); });
  }, [selected, data]);

  useEffect(() => {
    const p = new URLSearchParams(params);
    if (selected) p.set("entity", selected); else p.delete("entity");
    setParams(p, { replace: true });
  }, [selected]); // eslint-disable-line react-hooks/exhaustive-deps

  const typeCounts = useMemo(() => {
    const c: Record<string, number> = {};
    data?.nodes.forEach((n) => { c[n.type] = (c[n.type] ?? 0) + 1; });
    return c;
  }, [data]);

  if ((status === "backend_down" || status === "neo4j_down" || status === "loading") && !data) {
    return <StatePanel kind={status} onRetry={refresh} />;
  }
  const kind = error && !data ? errorKind(error) : null;
  if (kind) return <StatePanel kind={kind} onRetry={() => { setError(null); refresh(); }} detail={(error as Error).message} />;

  const shownTypes = types ?? allTypes;
  const toggle = (list: string[], v: string) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);
  const zoom = (f: number) => {
    const cy = cyRef.current;
    if (cy) cy.zoom({ level: cy.zoom() * f, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
  };

  return (
    <main className="page">
      <aside className="card graph-filters">
        <label className="field" htmlFor="find">
          <span style={{ fontWeight: 600 }}>Find entity</span>
          <input id="find" type="search" list="entity-names" placeholder="e.g. GPU, Bosch" value={find}
                 onChange={(e) => {
                   setFind(e.target.value);
                   const hit = data?.nodes.find((n) => n.name.toLowerCase() === e.target.value.toLowerCase());
                   if (hit) setSelected(hit.id);
                 }}
                 onKeyDown={(e) => {
                   if (e.key !== "Enter") return;
                   const q = find.toLowerCase();
                   const hit = data?.nodes.find((n) => n.name.toLowerCase().includes(q));
                   if (hit) setSelected(hit.id);
                 }} />
          <datalist id="entity-names">
            {data?.nodes.map((n) => <option key={n.id} value={n.name} />)}
          </datalist>
        </label>
        <fieldset className="group">
          <legend>Meetings</legend>
          {available.map((m) => (
            <label key={m} className="cb">
              <input type="checkbox" checked={(meetings ?? available).includes(m)}
                     onChange={() => setMeetings(toggle(meetings ?? available, m))} />
              {m}
            </label>
          ))}
        </fieldset>
        <fieldset className="group">
          <legend>Entity types</legend>
          {allTypes.map((t) => (
            <label key={t} className="cb">
              <input type="checkbox" checked={shownTypes.includes(t)}
                     onChange={() => setTypes(toggle(shownTypes, t))} />
              <Glyph shape={SHAPES[t] ?? "ellipse"} />
              {t.charAt(0) + t.slice(1).toLowerCase()}
              <span className="count">{typeCounts[t] ?? 0}</span>
            </label>
          ))}
        </fieldset>
        <label className="cb" style={{ paddingTop: 12, borderTop: "1px solid var(--line)" }}>
          <input type="checkbox" checked={hideDiscussed} onChange={(e) => setHideDiscussed(e.target.checked)} />
          Hide <span className="mono">discussed</span> edges
        </label>
        {hideDiscussed && data && (
          <span className="xsmall muted" style={{ marginTop: -12 }}>{data.counts.hidden_discussed} discussed edges hidden</span>
        )}
      </aside>

      <section className="card graph-main">
        <div className="row" style={{ padding: "12px 14px", borderBottom: "1px solid var(--border)", gap: 8 }}>
          <span className="small muted grow">
            {data ? `${data.counts.nodes_shown} nodes · ${data.counts.edges_shown} edges shown` : "Loading graph…"}
          </span>
          <button type="button" className="btn-tool" aria-label="Zoom in" onClick={() => zoom(1.25)}>+</button>
          <button type="button" className="btn-tool" aria-label="Zoom out" onClick={() => zoom(0.8)}>−</button>
          <button type="button" className="btn-tool" style={{ width: "auto", padding: "0 12px", fontSize: 14 }}
                  onClick={() => cyRef.current?.fit(undefined, 24)}>Fit</button>
        </div>
        {data?.capped && <div className="banner" style={{ borderRadius: 0 }}>{data.cap_notice}</div>}
        <div className="canvas">
          <div className="cy" ref={boxRef} />
          {(status === "empty" || (data && !data.nodes.length) || (meetings && !meetings.length)) && (
            <div className="overlay">
              {status === "empty"
                ? "The graph is empty: no meetings have been processed yet."
                : meetings && !meetings.length ? "Select at least one meeting." : "No entities match these filters."}
            </div>
          )}
        </div>
        <div className="card-foot" style={{ padding: "10px 14px" }}>
          Shape = entity type, ring = selected. Labels show for entities with {LABEL_MIN_DEGREE}+ edges; select one to see its edges.
        </div>
      </section>

      <aside className="card graph-panel">
        {!selected && (
          <p className="small muted" style={{ margin: 0 }}>
            Select an entity in the graph, or find one by name, to see its meetings and edges.
          </p>
        )}
        {selected && !entity && (
          <p className="small muted" style={{ margin: 0 }}>
            {entityMissing ? `“${selected}” is not in the graph.` : `Loading ${selected}…`}
          </p>
        )}
        {entity && (
          <>
            <div className="stack" style={{ gap: 4 }}>
              <span className="type-label">{entity.type}</span>
              <h2 style={{ fontSize: 20 }}>{entity.name}</h2>
              <span className="small muted" title={entity.aliases_note ?? ""}>
                Merged aliases: {entity.aliases_recorded ? (entity.aliases?.join(", ") || "none") : "not recorded"}
              </span>
            </div>
            <div className="stack" style={{ gap: 6 }}>
              <h3>Mentioned in</h3>
              <div className="row" style={{ gap: 6 }}>
                {entity.meetings.map((m) => <Link key={m} className="pill" to={`/meetings/${m}`}>{m}</Link>)}
              </div>
            </div>
            <div className="stack" style={{ gap: 8 }}>
              <h3>Edges ({entity.edges.length})</h3>
              <div className="stack" style={{ gap: 8, maxHeight: 300, overflowY: "auto" }}>
                {entity.edges.map((e, i) => (
                  <div key={i} className="edge-item">
                    <span>
                      <span className="rel">{e.relation} {e.direction === "out" ? "→" : e.direction === "in" ? "←" : "↺"}</span>{" "}
                      <button type="button" className="linkish" onClick={() => setSelected(e.other)}>{e.other}</button>
                    </span>
                    <span className="xsmall muted">
                      {e.meeting_id} · {e.timestamp}{e.speaker ? ` · ${e.speaker}` : ""}
                    </span>
                  </div>
                ))}
              </div>
            </div>
            <Link className="btn btn-primary" to={`/ask?q=${encodeURIComponent(`What do the meetings say about ${entity.name}?`)}`}>
              Ask about {entity.name}
            </Link>
            <button type="button" className="btn btn-secondary" onClick={() => setShowChunks(!showChunks)}>
              {showChunks ? "Hide" : "Show"} source transcript chunks ({entity.chunks.length})
            </button>
            {showChunks && (
              <div className="stack" style={{ gap: 6 }}>
                {entity.chunks.map((c) => (
                  <Link key={c.chunk_id} className="small" to={`/meetings/${c.meeting_id}?chunk=${encodeURIComponent(c.chunk_id)}`}>
                    {c.meeting_id} <span className="mono muted">{c.start_ts}–{c.end_ts}</span> · {c.speakers.join(", ")}
                  </Link>
                ))}
              </div>
            )}
          </>
        )}
      </aside>
    </main>
  );
}
