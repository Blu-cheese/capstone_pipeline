import type { ReactNode } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { ApiError } from "../api";
import { useHealth, type HealthStatus } from "./health";

const INDICATOR: Record<HealthStatus, { text: string; tone: string }> = {
  loading: { text: "Neo4j: checking…", tone: "muted" },
  ok: { text: "Neo4j: connected", tone: "ok" },
  empty: { text: "Neo4j: connected · graph empty", tone: "warn" },
  neo4j_down: { text: "Neo4j: unreachable", tone: "bad" },
  backend_down: { text: "Backend: unreachable", tone: "bad" },
};

export function Layout() {
  const { status, health, refresh } = useHealth();
  const ind = INDICATOR[status];
  const graphName = health?.graph_name;
  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">KG</div>
            Meeting KG
          </div>
          <nav className="nav">
            <NavLink to="/" end className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Meetings
            </NavLink>
            <NavLink to="/graph" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Graph
            </NavLink>
            <NavLink to="/ask" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Ask
            </NavLink>
          </nav>
          {graphName && (
            <span className={`graph-badge ${graphName === "demo copy" ? "demo" : ""}`}
                  title={graphName === "demo copy"
                    ? "The demo copy: a second Neo4j restored from a dump. Uploads and reprocessed meetings live here."
                    : "The measured graph: the 362 entities and 469 relations the report and paper cite."}>
              Graph: {graphName}
            </span>
          )}
          <div className={`indicator mono tone-${ind.tone}`} title="From GET /health, checked every 10 s">
            <span className="dot" />
            {ind.text}
          </div>
        </div>
      </header>
      {status === "backend_down" && (
        <div className="topbanner bad" role="alert">
          <span>The backend at <code>localhost:8000</code> is not reachable. Retrying every 10 s; the page keeps what it last loaded.</span>
          <button type="button" className="btn-small" onClick={refresh}>Retry</button>
        </div>
      )}
      {status === "neo4j_down" && (
        <div className="topbanner bad" role="alert">
          <span>Neo4j is not reachable (<code>docker start capstone-neo4j</code>). Retrying every 10 s; the page keeps what it last loaded.</span>
          <button type="button" className="btn-small" onClick={refresh}>Retry</button>
        </div>
      )}
      <Outlet />
    </div>
  );
}

// Full-width state panel used when a screen cannot show data. Never a blank page.
export function StatePanel({ kind, onRetry, detail }: { kind: HealthStatus | "error"; onRetry?: () => void; detail?: string }) {
  const content: Record<string, { title: string; body: ReactNode }> = {
    loading: { title: "Connecting to the backend…", body: <p>Checking the backend and Neo4j.</p> },
    backend_down: {
      title: "The backend is not reachable",
      body: (
        <>
          <p>The app could not reach the API at <code>/api</code> (proxied to port 8000). Start the backend from <code>capstone_pipeline</code>:</p>
          <pre>app/backend/venv/bin/python -m uvicorn app.backend.main:app --port 8000</pre>
        </>
      ),
    },
    neo4j_down: {
      title: "Neo4j is not reachable",
      body: (
        <>
          <p>The backend is running, but it cannot connect to the graph database. Start the container:</p>
          <pre>docker start capstone-neo4j</pre>
        </>
      ),
    },
    empty: {
      title: "The graph is empty",
      body: <p>Neo4j is running but holds no entities yet. Process meetings with the pipeline first (see docs/DEMO.md).</p>,
    },
    error: { title: "Something went wrong", body: <p>{detail}</p> },
  };
  const c = content[kind] ?? content.error;
  return (
    <main className="page">
      <section className="card state-panel" role="alert">
        <h1>{c.title}</h1>
        {c.body}
        {detail && kind !== "error" && <p className="muted small">{detail}</p>}
        {onRetry && (
          <button type="button" className="btn btn-secondary" onClick={onRetry}>
            Retry
          </button>
        )}
      </section>
    </main>
  );
}

export function errorKind(e: unknown): HealthStatus | "error" {
  if (e instanceof ApiError) return e.kind === "http" ? "error" : e.kind;
  return "error";
}
