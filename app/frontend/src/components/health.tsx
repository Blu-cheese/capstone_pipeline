import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, ApiError, type Health } from "../api";

export type HealthStatus = "loading" | "ok" | "empty" | "backend_down" | "neo4j_down";

interface HealthState {
  status: HealthStatus;
  health: Health | null;
  refresh: () => void;
}

const Ctx = createContext<HealthState>({ status: "loading", health: null, refresh: () => {} });

// Polls GET /health so the header and every screen reflect a real check.
export function HealthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<HealthStatus>("loading");
  const [health, setHealth] = useState<Health | null>(null);

  const refresh = useCallback(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        if (!h.neo4j.reachable) setStatus("neo4j_down");
        else if (h.graph && h.graph.entities === 0) setStatus("empty");
        else setStatus("ok");
      })
      .catch((e) => {
        setHealth(null);
        setStatus(e instanceof ApiError && e.kind === "neo4j_down" ? "neo4j_down" : "backend_down");
      });
  }, []);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 10000);
    return () => clearInterval(t);
  }, [refresh]);

  return <Ctx.Provider value={{ status, health, refresh }}>{children}</Ctx.Provider>;
}

export const useHealth = () => useContext(Ctx);
