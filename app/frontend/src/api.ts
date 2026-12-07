// Typed client for the Track A backend (app/backend/main.py), reached via /api.

export type ErrorKind = "backend_down" | "neo4j_down" | "http";

export class ApiError extends Error {
  kind: ErrorKind;
  status: number;
  code: string;
  constructor(kind: ErrorKind, status: number, message: string, code = "") {
    super(message);
    this.kind = kind;
    this.status = status;
    this.code = code;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  const isForm = typeof FormData !== "undefined" && init?.body instanceof FormData;
  try {
    res = await fetch(`/api${path}`, {
      ...init,
      // A FormData upload sets its own multipart Content-Type.
      headers: isForm ? { ...(init?.headers ?? {}) } : { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (e) {
    // A request the page stopped itself (api.ask's time limit) is not a dead backend.
    if (e instanceof DOMException && e.name === "AbortError") {
      throw new ApiError("http", 0, "The question took too long (over 45 s) and was stopped. Try again.", "timeout");
    }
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
    // Job and upload errors come as {detail: {message, code}}; validation errors as a list.
    const d = body?.detail;
    const detail = typeof d === "string" ? d
      : d && typeof d === "object" && "message" in d ? String(d.message)
      : Array.isArray(d) ? d.map((x: any) => x?.msg ?? JSON.stringify(x)).join("; ")
      : JSON.stringify(d ?? text);
    const code = d && typeof d === "object" && "code" in d ? String(d.code) : "";
    throw new ApiError("http", res.status, detail || `HTTP ${res.status}`, code);
  }
  if (body === null) throw new ApiError("backend_down", res.status, "The backend sent no data.");
  return body as T;
}

// ------------------------------------------------------------------ types

export interface Health {
  backend: string;
  graph_name?: string;          // "measured" | "demo copy"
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
  status: string;               // "In graph" | "Reprocessed" | "Not in graph"
  source?: "frozen" | "folder";
  frozen?: boolean;
}

export interface PipelineStage {
  stage: "diarize" | "parse" | "extract" | "resolve" | "write";
  status: string;
  detail: string;
}

export interface MeetingsResp {
  meetings: MeetingRow[];
  summary: { meetings: number; entities: number; relations: number; speakers: number;
             discussed?: number; discussed_share?: number | null };
  graph_name?: string;
  measured?: { entities: number; relations: number; precision_pct: number; text: string };
  jobs?: Job[];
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
  source?: "frozen" | "folder";
  labellable?: boolean;
  has_audio?: boolean;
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

// What contributed to the answer (run 3): the kept lines cite graph facts,
// transcript excerpts or both; meta = the meeting list; refused = write attempt.
export type AskMode = "graph+transcript" | "graph" | "transcript" | "meta" | "refused" | "none";
export type AskRoute = "refused" | "meta" | "off_topic" | "union" | "graph_only" | "transcript_only";
export type MeetingAnswerMode = "graph+transcript" | "graph" | "transcript" | "none";
export interface AskStage { status: "ok" | "timeout" | "error" | "rejected" | "skipped"; error?: string | null }

export interface AskResp {
  question: string;
  mode_requested?: string;
  meetings_in_scope: string[];
  mode: AskMode;
  route: AskRoute;
  message: string | null;
  notices: string[];
  stages: Partial<Record<"topic" | "cypher" | "retrieval" | "answer", AskStage>>;
  question_for_search?: string;
  fallback_reason: string | null;
  fallback_meetings: string[];
  similarity_floor: number;
  cypher: null | {
    query: string;
    attempts: { cypher: string; outcome: string; rows?: number; error?: string }[];
    row_count: number;
    truncated: boolean;
    error: string | null;
    rejected_write?: boolean;
  };
  rows: { row_id: string; values: Record<string, unknown>; triple_ids: string[]; sources: Citation[] }[];
  chunks: AskChunk[];
  retrieval_error: string | null;
  answer: {
    meetings: {
      meeting_id: string;
      mode: MeetingAnswerMode;
      status: "answered" | "no_match";
      reason: string | null;
      lines: { text: string; source?: "graph" | "transcript"; citation: Citation }[];
    }[];
    no_match: string[];
    lines_returned: number;
    lines_dropped_uncited: number;
    lines_dropped_irrelevant?: number;
    meta_lines: { meeting_id: string; text: string }[];
    searched: string[];
  };
  timing: Record<string, number>;
}

export interface LabelOptions {
  judgements: string[];
  error_types: { id: string; label: string }[];
  demo_mode?: boolean;
  labels_file?: string;
}

// ------------------------------------------------------------ upload jobs

export type StageName = "diarize" | "parse" | "confirm_speakers" | "extract" | "resolve" | "write";
export type StageStatus = "pending" | "running" | "waiting" | "done" | "skipped" | "failed" | "cancelled" | "not_run";

export interface JobWarning { label: string | null; name?: string; kind: string; message: string;
                              evidence?: { start: number; text: string; addressed?: string }[] }

export interface JobStage {
  status: StageStatus;
  counter: { done: number; total: number | null; unit: string; voices?: number } | null;
  started_at: number | null;
  finished_at: number | null;
  elapsed_s: number | null;
  warnings: JobWarning[];
  error: null | { message?: string; failures?: { check: string; message: string }[]; [k: string]: unknown };
}

export interface SpeakerCard {
  label: string;
  turns: number;
  samples: { timestamp: string; start: number; text: string }[];
  proposed: string | null;
  source: "model" | "elimination" | null;
  warnings: JobWarning[];
}

export interface Job {
  job_id: string;
  meeting_id: string;
  kind: "audio" | "transcript";
  filename: string;
  model: string;
  date: string;
  attendees: string[];
  replace: boolean;
  graph: string;
  status: "queued" | "running" | "waiting" | "done" | "failed" | "cancelled";
  created_at: number;
  finished_at: number | null;
  elapsed_s: number;
  stages: Record<StageName, JobStage>;
  stage_order: StageName[];
  current_stage: StageName | null;
  speakers: SpeakerCard[];
  confirmed: Record<string, string> | null;
  error: null | { stage: string | null; message: string; parse?: { message?: string } };
  result: null | { written?: boolean; triples?: number; chunks?: number; relations?: number };
  nothing_written: boolean;
}

export interface ModelInfo { id: string; label: string; note: string | null; default: boolean;
                             available: boolean; unavailable_reason: string | null }

export const NOT_ATTENDEE = "__not_attendee__";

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
  // The backend answers within about 20 s; 45 s is the page's own limit, so a
  // hung request ends in a message instead of a spinner that never stops.
  ask: (question: string, meetings: string[] | null, mode: string) => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 45_000);
    return request<AskResp>("/ask", { method: "POST", body: JSON.stringify({ question, meetings, mode }), signal: ctl.signal })
      .finally(() => clearTimeout(timer));
  },
  labelOptions: () => request<LabelOptions>("/labels/options"),
  models: () => request<{ models: ModelInfo[] }>("/models"),
  upload: (form: FormData) => request<Job>("/meetings", { method: "POST", body: form }),
  job: (id: string) => request<Job>(`/jobs/${encodeURIComponent(id)}`),
  jobCurrent: () => request<{ job: Job | null }>("/jobs/current"),
  confirmSpeakers: (id: string, mapping: Record<string, string>) =>
    request<Job>(`/jobs/${encodeURIComponent(id)}/speakers`, { method: "POST", body: JSON.stringify({ mapping }) }),
  cancelJob: (id: string) => request<Job>(`/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  askFeedback: (b: { question: string; useful: boolean; mode: string | null; meetings: string[] | null; lines_returned: number }) =>
    request<{ ok: boolean }>("/ask/feedback", { method: "POST", body: JSON.stringify(b) }),
  audioUrl: (id: string) => `/api/meetings/${encodeURIComponent(id)}/audio`,
  addLabel: (b: { triple_id: string; judgement: string; annotator: string; error_type: string | null }) =>
    request<TripleLabel & { in_sample: boolean }>("/labels", { method: "POST", body: JSON.stringify(b) }),
};

export const FROZEN_MEETINGS = ["meeting_001", "meeting_002", "meeting_003", "meeting_004", "meeting_005"];

export const STAGE_LABELS: Record<StageName, string> = {
  diarize: "Diarize",
  parse: "Parse",
  confirm_speakers: "Confirm speakers",
  extract: "Extract",
  resolve: "Resolve",
  write: "Write",
};
