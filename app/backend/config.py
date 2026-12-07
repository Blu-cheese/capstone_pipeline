"""
Paths and settings for the Track A backend. Everything the backend reads or
writes is named here, so nothing else hardcodes a path.
"""
import os
from pathlib import Path
from urllib.parse import urlparse

from utils.env import load_env

load_env()   # capstone_pipeline/.env; real environment variables still win

REPO = Path(__file__).resolve().parents[2]          # capstone_pipeline/
RESULTS = REPO / "results" / "track_a"

# --- Which graph is live (TRACK_A_UI_FINAL.md decision 2). "measured" is the
# frozen graph the paper cites (container capstone-neo4j, bolt 7687). "demo copy"
# is a second container restored from a dump (capstone-neo4j-demo, bolt 7688),
# the only place reprocessed or uploaded meetings may be written. One .env line
# switches: TRACK_A_GRAPH=demo (anything else, or unset, means measured).
GRAPHS = {
    "measured": {"name": "measured", "uri": "bolt://localhost:7687", "container": "capstone-neo4j"},
    "demo": {"name": "demo copy", "uri": "bolt://localhost:7688", "container": "capstone-neo4j-demo"},
}
MEASURED_BOLT_PORT = 7687
_GRAPH_KEY = "demo" if os.getenv("TRACK_A_GRAPH", "measured").strip().lower() in ("demo", "demo copy") else "measured"
GRAPH_NAME = GRAPHS[_GRAPH_KEY]["name"]

# --- Neo4j. The password is read from the environment / .env, never passed on a
# command line (Adithya, run 1 Phase 0). NEO4J_URI, if set, overrides the graph's URI.
NEO4J_URI = os.getenv("NEO4J_URI", GRAPHS[_GRAPH_KEY]["uri"])
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "capstone123")


def is_measured_graph(uri: str = None, name: str = None) -> bool:
    """True if writes could reach the measured graph: the name says "measured",
    or the URI points at the measured container's bolt port. Both must say
    "demo copy" before a frozen meeting id may be replaced."""
    uri = NEO4J_URI if uri is None else uri
    name = GRAPH_NAME if name is None else name
    try:
        port = urlparse(uri).port or 7687
    except ValueError:
        return True
    return name != "demo copy" or port == MEASURED_BOLT_PORT

# --- Frozen graph (TRACK_A_UI_SPEC.md §0)
FROZEN_STATS = RESULTS / "graph_stats_frozen.json"
FROZEN_MEETINGS = [f"meeting_{i:03d}" for i in range(1, 6)]
DUMP = REPO / "data" / "backups" / "neo4j_capstone_20261123.dump"     # gitignored
DUMP_SHA256 = "942aacdfe0f1531e991a5c95f8368dd5a8543bfca085034c17d7428102041d4c"

# --- Inputs of the frozen meetings
TRANSCRIPTS_DIR = REPO / "test_data" / "processed"   # meeting_00N.srt, byte-identical to whisper-diarization/
TRIPLES_DIR = REPO / "output"                        # triples_meeting_00N.json, match the DB edges 1:1
AUDIO_DIR = REPO.parent / "whisper-diarization"      # meeting_00N.mp3, local only
ROSTERS = REPO / "data" / "rosters.json"
MEETING_DATES = REPO / "data" / "meeting_dates.json"
ADHERENCE = REPO / "output" / "adherence_constrained.json"
COVERAGE = REPO / "output" / "coverage.json"
SPEAKER_MAPS = RESULTS / "speaker_maps.json"         # derived once from the triples' window_text

# --- New and reprocessed meetings: their own folder each, never output/.
# Nothing the frozen numbers come from (output/, data/rosters.json,
# data/meeting_dates.json, speaker_maps.json) is written for them.
MEETINGS_DIR = RESULTS / "meetings"                  # meetings/<meeting_id>/...
FROZEN_OUTPUT_PATHS = [TRIPLES_DIR, TRANSCRIPTS_DIR, ROSTERS, MEETING_DATES, SPEAKER_MAPS, FROZEN_STATS]

# --- Windowing: must match the run that built the frozen graph
WINDOW_SIZE = 15
WINDOW_OVERLAP = 5

# --- Extraction / answering model. Gemini 2.5 Flash-Lite only (Gate 1 decision 4).
LLM_MODEL = "gemini-2.5-flash-lite"

# --- Upload jobs (TRACK_A_UI_FINAL.md run 1, Phase 3). One job at a time.
JOBS_DIR = RESULTS / "jobs"                          # gitignored: uploads and job state
UPLOAD_MAX_BYTES = 100 * 1024 * 1024
TRANSCRIPT_EXTS = (".srt", ".txt")
AUDIO_EXTS = (".mp3", ".wav", ".m4a")
EXTRACT_REQUEST_DELAY_S = 0.2                        # the Aug 31 frozen run's --request-delay
# Extraction models offered by the upload form. Flash-Lite is the default and
# the frozen graph's model (unchanged). gemini-3.8-flash is Track B's second
# teacher, called exactly as the labeller calls it (labeling/label_corpus.py
# TEACHERS: thinking_level low); thinking counts against max_tokens, so it gets
# more room. Llama runs on a local Ollama server and is offered only when that
# server answers (and is slow; Llama 3.1 8B needs about 5 GB).
MODELS = [
    {"id": "gemini-2.5-flash-lite", "label": "Gemini 2.5 Flash-Lite", "default": True,
     "note": "default, the measured graph's model"},
    {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash",
     "note": "Track B's second teacher (thinking level low)",
     "request_extra": {"extra_body": {"google": {"thinking_config": {"thinking_level": "low"}}}},
     "max_tokens": 4000},
    {"id": "llama3.1:8b", "label": "Llama 3.1 8B", "note": "local, slow", "local": True,
     "base_url": "http://localhost:11434/v1", "api_key": "ollama"},
]
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

# --- Diarization (audio uploads only): whisper-diarization in its own conda env,
# run as a subprocess in the job folder (diarize.py writes next to its input).
DIARIZE_PYTHON = "/opt/homebrew/Caskroom/miniconda/base/envs/whisper-diarization/bin/python"
DIARIZE_SCRIPT = REPO.parent / "whisper-diarization" / "diarize.py"
DIARIZE_ARGS = ["--device", "cpu", "--no-stem", "--whisper-model", "medium.en", "--batch-size", "8"]
DIARIZE_TIMEOUT_S = 3600

# --- Safety switch: TRACK_A_NO_LLM=1 makes every LLM call in the backend refuse
# (speaker naming, extraction, /ask's Cypher and answer calls). Used for UI work
# that must not reach Gemini (run 1); retrieval (MiniLM, local) still works.
NO_LLM = os.getenv("TRACK_A_NO_LLM", "").strip() not in ("", "0", "false", "no")


class LLMDisabled(RuntimeError):
    pass


def llm_guard(what: str) -> None:
    if NO_LLM:
        raise LLMDisabled(f"LLM calls are switched off on this backend (TRACK_A_NO_LLM): {what}")


# --- Ask feedback ("Was this answer useful?"): its own append-only file, never
# mixed with the held-out QA results. Gitignored.
ASK_FEEDBACK = RESULTS / "ask_feedback.jsonl"

# --- /ask (spec §2.4)
VECTOR_INDEX = "chunk_embedding"
# The cited-answer step runs at temperature 0 (Gate 2 follow-up). Cypher
# generation keeps query.py's own setting, so it is the same code as the CLI.
ANSWER_TEMPERATURE = 0.0
TOP_K_PER_MEETING = 5            # retrieval: top chunks per meeting above the floor (3 -> 5 at Gate 2)
MAX_CYPHER_CHUNKS_PER_MEETING = 5   # cypher+chunks: cited chunks per meeting, most-cited first
# Raw cosine similarity (Neo4j's vector score is (1 + cos) / 2; retrieval.py converts).
# Chosen ONCE from the tuning questions (results/track_a/tuning_questions.json,
# results/track_a/retrieval_tuning.json) after the held-out set was committed
# (999dec4). FROZEN: do not retune on the held-out questions.
# Rule: largest floor keeping every relevant chunk the top-3 cut reaches
# (lowest 0.3025). It is a weak filter; see retrieval_tuning.json "finding".
SIMILARITY_FLOOR = 0.30

# --- /ask, run 3 (TRACK_A_UI_FINAL.md section 7): router, then a union of
# read-only Cypher and transcript retrieval, one cited answer with a relevance gate.
# Retrieval in the union: the top 3 chunks per meeting above the floor (the cut
# the floor was tuned at, above) plus the top 8 overall above the floor.
ASK_TOP_K_PER_MEETING = 3
ASK_TOP_K_OVERALL = 8
# Seconds. Topic check, Cypher and retrieval run in parallel from the start;
# the answer call follows. Worst case about 9 + 12 = 21 s. llm_call bounds each
# HTTP call to Gemini inside the Cypher stage (generate, repair, broaden).
# answer was 10 s until the bank's broad person questions ("What did Jaishree
# approve?") timed out at 10-11 s (results/track_a/panel_bank/after_v4.json).
ASK_TIMEOUTS_S = {"topic": 6, "cypher": 9, "retrieval": 8, "answer": 12, "llm_call": 6}
# Names as speech recognition wrote them -> the merged names the graph and the
# speaker maps use (run 3: the transcripts have Pawan, Jaishree, Jai Sri, Mira;
# the graph has "Qumar" for Kumar and "Dr. Tetna" for Chetana). Applied to the
# question before Cypher and retrieval; the answer call sees both versions.
NAME_ALIASES = {"pawan": "Pavan", "jaishree": "Jayashree", "jaishri": "Jayashree", "jai sri": "Jayashree",
                "jai shree": "Jayashree", "jayshree": "Jayashree", "mira": "Meera", "qumar": "Kumar",
                "tetna": "Chetana"}
# Spellings the graph itself still stores as separate person nodes (the Cypher
# prompt tells the generator to match them too).
NAME_VARIANTS_IN_GRAPH = {"Meera": ["Mira"], "Kumar": ["Qumar"], "Chetana": ["Dr. Tetna"]}

# --- /graph (spec §2.5)
MAX_GRAPH_NODES = 500

# --- Labelling (spec §2.6)
LABEL_SAMPLE = RESULTS / "label_sample.json"
# TRACK_A_LABELS_FILE redirects label writes (e.g. for the panel demo), so demo
# clicks never land in the real, append-only labels file.
TRIPLE_LABELS = Path(os.getenv("TRACK_A_LABELS_FILE", str(RESULTS / "triple_labels.jsonl")))
