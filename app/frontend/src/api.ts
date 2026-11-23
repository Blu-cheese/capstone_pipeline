// Typed client for the Track A backend (app/backend/main.py), reached via /api.

export type ErrorKind = "backend_down" | "neo4j_down" | "http";

export class ApiError extends Error {
  kind: ErrorKind;
  status: number;
  constructor(kind: ErrorKind, status: number, message: string) {
    super(message);
    this.kind = kind;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError("backend_down", 0, "The backend could not be reached.");
  }
  const text = await res.text();
  let body: any = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!res.ok) {
    if (res.status === 503 && body?.detail === "neo4j_unreachable") {
      throw new ApiError("neo4j_down", 503, "Neo4j is not reachable.");
    }
    // The dev proxy answers 5xx with a non-JSON body when the backend is down.
    if (body === null && res.status >= 500) {
      throw new ApiError("backend_down", res.status, "The backend could not be reached.");
    }
    const detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail ?? text);
    throw new ApiError("http", res.status, detail || `HTTP ${res.status}`);
  }
  if (body === null) throw new ApiError("backend_down", res.status, "The backend sent no data.");
  return body as T;
}

// ------------------------------------------------------------------ types

export interface Health {
  backend: string;
  neo4j: { reachable: boolean; version: string | null };
  graph?: { entities: number; chunks: number } | null;
}

export interface MeetingRow {
  meeting_id: string;
  date: string | null;
  duration: string;
  duration_s: number;
  speakers: string[];
  speaker_count: number;
  model: string;
  relations: number;
  entities: number;
  chunks: number;
  status: string;
}

export interface PipelineStage {
  stage: "diarize" | "parse" | "extract" | "resolve" | "write";
  status: string;
  detail: string;
}

export interface MeetingsResp {
  meetings: MeetingRow[];
  summary: { meetings: number; entities: number; relations: number; speakers: number };
  pipeline: {
    label: string;
    stages: PipelineStage[];
    parse_checks: { meeting_id: string; passed: boolean; utterances: number; speakers: number; message: string | null }[];
    warnings: string[];
    model: string;
    adherence_pct: number;
  };
}

export interface Utterance {
  index: number;
  speaker: string;
  speaker_id: string;
  start: number;
  end: number;
  timestamp: string;
  text: string;
  chunk_ids: string[];
}

export interface ChunkInfo {
  chunk_id: string;
  window_index: number;
  utterance_start: number;
  utterance_end: number;
  start_ts: string;
  end_ts: string;
  speakers: string[];
  triple_ids: string[];
}

export interface TripleLabel {
  annotator: string;
  judgement: "correct" | "wrong" | "unsure";
  error_type: string | null;
  timestamp: string;
}

export interface Triple {
  triple_id: string;
  subject: string;
  subject_type: string;
  relation: string;
  object: string;
  object_type: string;
  confidence: number;
  utterance_index: number | null;
  speaker: string | null;
  timestamp: string;
  chunk_ids: string[];
  in_sample: boolean;
  labels: TripleLabel[];
}

export interface MeetingDetail {
  meeting_id: string;
  date: string | null;
  duration: string;
  model: string;
  speakers: string[];
  stats: {
    speaker_turns: number;
    triples: number;
    entities: number;
    new_entities: number;
    merged_entities: number;
    sample_triples: number;
    reviewed_sample_triples: number;
  };
  utterances: Utterance[];
  chunks: ChunkInfo[];
  triples: Triple[];
}

export interface GraphNode {
  id: string;
  name: string;
  type: string;
  degree: number;
  meetings: string[];
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  relation: string;
  meeting_id: string;
  timestamp: string;
}

export interface GraphResp {
  nodes: GraphNode[];
  edges: GraphEdge[];
  counts: { nodes_shown: number; edges_shown: number; nodes_total: number; edges_total: number; hidden_discussed: number };
  capped: boolean;
  cap: number;
  cap_notice: string | null;
  available: { meetings: string[]; types: string[] };
}

export interface EntityResp {
  name: string;
  type: string;
  aliases: string[] | null;
  aliases_recorded: boolean;
  aliases_note: string | null;
  meetings: string[];
  edges: {
    triple_id: string | null;
    direction: "out" | "in" | "self";
    relation: string;
    other: string;
    other_type: string;
    meeting_id: string;
    timestamp: string;
    speaker: string | null;
  }[];
  chunks: { chunk_id: string; meeting_id: string; start_ts: string; end_ts: string; speakers: string[] }[];
}

export interface Citation {
  meeting_id: string;
  utterance: string;
  utterance_index: number;
  speaker: string;
  timestamp: string;
  chunk_ids: string[];
  quote: string;
}

export interface AskChunk {
  chunk_id: string;
  meeting_id: string;
  start_ts: string;
  end_ts: string;
  speakers: string[];
  similarity: number | null;
  source: "cited_by_rows" | "retrieval";
  linked_entities: string[];
  utterances: { utterance: string; index: number; speaker: string; timestamp: string; text: string }[];
}

export type AskMode = "cypher+chunks" | "retrieval" | "mixed" | "cypher";

export interface AskResp {
  question: string;
  meetings_in_scope: string[];
  mode: AskMode;
  fallback_reason: string | null;
  fallback_meetings: string[];
  similarity_floor: number;
  cypher: null | {
    query: string;
    attempts: { cypher: string; outcome: string; rows?: number; error?: string }[];
    row_count: number;
    truncated: boolean;
    error: string | null;
  };
  rows: { row_id: string; values: Record<string, unknown>; triple_ids: string[]; sources: Citation[] }[];
  chunks: AskChunk[];
  retrieval_error: string | null;
  answer: {
    meetings: {
      meeting_id: string;
      mode: AskMode;
      status: "answered" | "no_match";
      reason: string | null;
      lines: { text: string; citation: Citation }[];
    }[];
    no_match: string[];
    lines_returned: number;
    lines_dropped_uncited: number;
  };
  timing: Record<string, number>;
}

export interface LabelOptions {
  judgements: string[];
  error_types: { id: string; label: string }[];
}

// ---------------------------------------------------------------- calls

export const api = {
  health: () => request<Health>("/health"),
  meetings: () => request<MeetingsResp>("/meetings"),
  meeting: (id: string) => request<MeetingDetail>(`/meetings/${encodeURIComponent(id)}`),
  graph: (p: { meetings?: string[]; types?: string[]; hideDiscussed: boolean }) => {
    const q = new URLSearchParams();
    if (p.meetings?.length) q.set("meetings", p.meetings.join(","));
    if (p.types?.length) q.set("types", p.types.join(","));
    q.set("hide_discussed", String(p.hideDiscussed));
    return request<GraphResp>(`/graph?${q}`);
  },
  entity: (name: string) => request<EntityResp>(`/entities/${encodeURIComponent(name)}`),
  ask: (question: string, meetings: string[] | null, mode: string) =>
    request<AskResp>("/ask", { method: "POST", body: JSON.stringify({ question, meetings, mode }) }),
  labelOptions: () => request<LabelOptions>("/labels/options"),
  addLabel: (b: { triple_id: string; judgement: string; annotator: string; error_type: string | null }) =>
    request<TripleLabel & { in_sample: boolean }>("/labels", { method: "POST", body: JSON.stringify(b) }),
};

export const FROZEN_MEETINGS = ["meeting_001", "meeting_002", "meeting_003", "meeting_004", "meeting_005"];
